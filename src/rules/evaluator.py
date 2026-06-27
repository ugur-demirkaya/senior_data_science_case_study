import re
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
from typing import Any


_CLAUSE_RE = re.compile(r"^\s*(\w+)\s*(==|!=|>=|<=|>|<)\s*([0-9.]+)\s*$")
_OPS = {
    "==": np.equal,
    "!=": np.not_equal,
    ">": np.greater,
    "<": np.less,
    ">=": np.greater_equal,
    "<=": np.less_equal,
}


class RuleEvaluator:
    def __init__(self, rules_path: Path):
        self.rules_path = rules_path
        self.rules: list[dict] = []
        self.conflict_resolution: str = "max_boost"
        self._load_rules()

    def _load_rules(self) -> None:
        if not self.rules_path.exists():
            logger.warning(f"Rules file not found: {self.rules_path}")
            return

        with open(self.rules_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        self.rules = data.get("rules", [])
        self.conflict_resolution = data.get("conflict_resolution", "max_boost")
        self.rules.sort(key=lambda r: r.get("priority", 99))

        logger.info(f"Loaded {len(self.rules)} rules from {self.rules_path}")
        for rule in self.rules:
            logger.info(f"  {rule['id']}: {rule['name']} (priority={rule.get('priority', 99)})")

    def _evaluate_condition(self, condition: str, row: dict) -> bool:
        try:
            result = eval(condition, {"__builtins__": {}}, row)
            return bool(result)
        except Exception:
            return False

    def _format_explanation(self, template: str, row: dict) -> str:
        try:
            return template.format(**{k: v for k, v in row.items() if isinstance(v, (int, float, str))})
        except Exception:
            return template

    def evaluate_row(self, row: dict) -> dict:
        triggered = []
        for rule in self.rules:
            if self._evaluate_condition(rule["condition"], row):
                triggered.append({
                    "id": rule["id"],
                    "name": rule["name"],
                    "priority": rule.get("priority", 99),
                    "action": rule.get("action", "flag"),
                    "risk_boost": rule.get("risk_boost", 0),
                    "explanation": self._format_explanation(rule.get("explanation", ""), row),
                })
        return triggered

    def _vectorize_condition(self, condition: str, df: pd.DataFrame) -> pd.Series:
        mask = pd.Series(True, index=df.index)
        for clause in re.split(r"\s+and\s+", condition):
            m = _CLAUSE_RE.match(clause)
            if not m:
                logger.warning(f"Vektorize koşul parse edilemedi, fallback eval: {clause!r}")
                try:
                    col_vals = df.apply(lambda r: bool(eval(condition, {"__builtins__": {}}, r.to_dict())), axis=1)
                    return col_vals
                except Exception:
                    return pd.Series(False, index=df.index)
            col, op, val = m.group(1), m.group(2), float(m.group(3))
            if col not in df.columns:
                return pd.Series(False, index=df.index)
            mask = mask & _OPS[op](df[col], val)
        return mask

    def evaluate(self, df: pd.DataFrame, with_detailed_explanations: bool = False) -> pd.DataFrame:
        import time as _time
        t0 = _time.time()
        logger.info(f"Evaluating {len(self.rules)} rules on {len(df)} rows (vectorized)")

        rule_masks = {}
        for rule in self.rules:
            rule_masks[rule["id"]] = self._vectorize_condition(rule["condition"], df)

        rule_columns = {}
        triggered_counts = np.zeros(len(df), dtype=int)
        total_boost = np.zeros(len(df), dtype=float)
        max_boost = np.zeros(len(df), dtype=float)
        triggered_rule_ids = np.empty(len(df), dtype=object)
        triggered_rule_ids[:] = ""
        explanations = np.empty(len(df), dtype=object)
        explanations[:] = ""

        for rule in self.rules:
            rid = rule["id"]
            m = rule_masks[rid].values
            boost = float(rule.get("risk_boost", 0))
            triggered_counts += m.astype(int)
            boosts_i = m.astype(float) * boost
            total_boost += boosts_i
            max_boost = np.maximum(max_boost, boosts_i)
            rule_columns[f"rule_{rid}"] = np.where(m, boost, 0.0)
            hits = np.flatnonzero(m)
            if len(hits) == 0:
                continue
            short_tag = f"{rid}({rule['name']}: +{boost})"
            ids_at = list(triggered_rule_ids[hits])
            for k, s in enumerate(ids_at):
                ids_at[k] = rid if not s else f"{s},{rid}"
            triggered_rule_ids[hits] = np.array(ids_at, dtype=object)
            exp_at = list(explanations[hits])
            for k, s in enumerate(exp_at):
                exp_at[k] = short_tag if not s else f"{s} | {short_tag}"
            if with_detailed_explanations:
                tpl = rule.get("explanation", "")
                if tpl:
                    df_hits = df.iloc[hits]
                    for k, (_, row_vals) in enumerate(df_hits.iterrows()):
                        ctx = {c2: v for c2, v in row_vals.items() if isinstance(v, (int, float, str))}
                        try:
                            detail = tpl.format(**ctx)
                        except Exception:
                            detail = short_tag
                        exp_at[k] = detail
                else:
                    for k in range(len(exp_at)):
                        exp_at[k] = short_tag
            explanations[hits] = np.array(exp_at, dtype=object)

        result = pd.DataFrame(index=df.index)
        for col_name, values in rule_columns.items():
            result[col_name] = values

        result["rules_triggered_count"] = triggered_counts
        result["rules_triggered_ids"] = triggered_rule_ids

        if self.conflict_resolution == "max_boost":
            result["rule_risk_boost"] = max_boost
            logger.info("Conflict resolution: max_boost")
        else:
            result["rule_risk_boost"] = total_boost
            logger.info("Conflict resolution: sum_boost")

        result["rule_explanation"] = explanations

        n_triggered = int((triggered_counts > 0).sum())
        elapsed = _time.time() - t0
        logger.info(f"Rule evaluation complete: {n_triggered}/{len(df)} rows triggered at least one rule ({elapsed:.2f}s)")

        for rule in self.rules:
            rid = rule["id"]
            n_hit = int((result[f"rule_{rid}"] > 0).sum())
            logger.info(f"  {rid} ({rule['name']}): {n_hit} hits")

        return result

    def reload_rules(self) -> None:
        self._load_rules()
        logger.info("Rules reloaded")

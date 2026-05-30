import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
from typing import Any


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

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Evaluating {len(self.rules)} rules on {len(df)} rows")

        rule_columns = {rule["id"]: np.zeros(len(df), dtype=float) for rule in self.rules}
        triggered_counts = np.zeros(len(df), dtype=int)
        total_boost = np.zeros(len(df), dtype=float)
        max_boost = np.zeros(len(df), dtype=float)
        explanations = [""] * len(df)
        triggered_rule_ids = [""] * len(df)

        for i, row in df.iterrows():
            row_dict = row.to_dict()
            row_triggered = self.evaluate_row(row_dict)

            if row_triggered:
                triggered_counts[i] = len(row_triggered)
                exp_parts = []
                rule_ids = []

                for t in row_triggered:
                    rule_columns[t["id"]][i] = t["risk_boost"]
                    rule_ids.append(t["id"])
                    exp_parts.append(f"{t['id']}({t['name']}: +{t['risk_boost']})")

                boosts = [t["risk_boost"] for t in row_triggered]
                total_boost[i] = sum(boosts)
                max_boost[i] = max(boosts)
                explanations[i] = " | ".join(exp_parts)
                triggered_rule_ids[i] = ",".join(rule_ids)

        result = pd.DataFrame(index=df.index)
        for rule_id, values in rule_columns.items():
            result[f"rule_{rule_id}"] = values

        result["rules_triggered_count"] = triggered_counts
        result["rules_triggered_ids"] = triggered_rule_ids

        if self.conflict_resolution == "max_boost":
            result["rule_risk_boost"] = max_boost
            logger.info(f"Conflict resolution: max_boost")
        else:
            result["rule_risk_boost"] = total_boost
            logger.info(f"Conflict resolution: sum_boost")

        result["rule_explanation"] = explanations

        n_triggered = (triggered_counts > 0).sum()
        logger.info(f"Rule evaluation complete: {n_triggered}/{len(df)} rows triggered at least one rule")

        for rule in self.rules:
            rid = rule["id"]
            n_hit = (result[f"rule_{rid}"] > 0).sum()
            logger.info(f"  {rid} ({rule['name']}): {n_hit} hits")

        return result

    def reload_rules(self) -> None:
        self._load_rules()
        logger.info("Rules reloaded")

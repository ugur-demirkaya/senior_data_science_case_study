import pandas as pd
from loguru import logger
from typing import Any
from pathlib import Path
from src.rules.evaluator import RuleEvaluator


class RuleEngine:
    def __init__(self, settings: Any):
        self.settings = settings
        rules_path = settings.config_dir / "fraud_rules.yaml"
        self.evaluator = RuleEvaluator(rules_path=rules_path)

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"RuleEngine: evaluating on {len(df)} rows")
        return self.evaluator.evaluate(df)

    def evaluate_with_score(
        self, df: pd.DataFrame, adjusted_score: pd.Series
    ) -> pd.DataFrame:
        rule_result = self.evaluate(df)

        final_score = adjusted_score + rule_result["rule_risk_boost"]
        final_score = final_score.clip(0.0, 1.0)

        result = rule_result.copy()
        result["anomaly_score_adjusted"] = adjusted_score
        result["anomaly_score_final"] = final_score
        result["total_risk_boost"] = rule_result["rule_risk_boost"]

        logger.info(
            f"RuleEngine: final score range [{final_score.min():.4f}, {final_score.max():.4f}], "
            f"mean={final_score.mean():.4f}"
        )
        return result

    def reload_rules(self) -> None:
        self.evaluator.reload_rules()

    def save_results(self, result_df: pd.DataFrame) -> None:
        output_path = self.settings.outputs_dir / "rule_evaluation.parquet"
        self.settings.outputs_dir.mkdir(parents=True, exist_ok=True)
        result_df.to_parquet(output_path, index=False)
        logger.info(f"Saved rule evaluation to {output_path}")

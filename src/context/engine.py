import pandas as pd
from loguru import logger
from typing import Any
from src.context.adjusters import (
    BaseAdjuster,
    BusinessHoursAdjuster,
    WeekendAdjuster,
    TrustedEntityAdjuster,
    HighVolumeAdjuster,
    VelocityAdjuster,
    AmountDeviationAdjuster,
)


class ContextEngine:
    def __init__(self, settings: Any):
        self.settings = settings
        self.adjusters: list[BaseAdjuster] = []
        self._adjustment_details: dict[str, pd.Series] = {}
        self._setup_adjusters()

    def _setup_adjusters(self) -> None:
        self.adjusters = [
            BusinessHoursAdjuster(boost=0.10),
            WeekendAdjuster(boost=0.05),
            TrustedEntityAdjuster(discount=-0.15, min_count=50),
            HighVolumeAdjuster(discount=-0.10, min_count=100),
            VelocityAdjuster(boost=0.20, threshold_seconds=300),
            AmountDeviationAdjuster(boost=0.15, high_boost=0.25),
        ]
        logger.info(f"ContextEngine: {len(self.adjusters)} adjusters initialized")

    def add_adjuster(self, adjuster: BaseAdjuster) -> None:
        self.adjusters.append(adjuster)
        logger.info(f"ContextEngine: added adjuster '{adjuster.name()}'")

    def adjust(self, df: pd.DataFrame, anomaly_score: pd.Series) -> pd.DataFrame:
        logger.info(f"ContextEngine: adjusting {len(df)} rows with {len(self.adjusters)} adjusters")

        self._adjustment_details = {}
        total_adjustment = pd.Series(0.0, index=df.index)
        explanations = pd.Series("", index=df.index)

        for adjuster in self.adjusters:
            adjustment = adjuster.adjust(df)
            self._adjustment_details[adjuster.name()] = adjustment
            total_adjustment += adjustment

            adjuster_exp = adjuster.explain(df, adjustment)
            has_exp = adjuster_exp != ""
            both = has_exp & (explanations != "")
            only_new = has_exp & (explanations == "")
            explanations[both] = explanations[both] + " | " + adjuster_exp[both]
            explanations[only_new] = adjuster_exp[only_new]

        adjusted_score = anomaly_score + total_adjustment
        adjusted_score = adjusted_score.clip(0.0, 1.0)

        result = pd.DataFrame(index=df.index)
        result["anomaly_score_raw"] = anomaly_score
        result["context_adjustment"] = total_adjustment
        result["anomaly_score_adjusted"] = adjusted_score
        result["context_explanation"] = explanations

        for name, adj in self._adjustment_details.items():
            result[f"ctx_{name}"] = adj

        logger.info(
            f"ContextEngine: adjustment range [{total_adjustment.min():.4f}, {total_adjustment.max():.4f}], "
            f"mean={total_adjustment.mean():.4f}"
        )
        logger.info(
            f"ContextEngine: adjusted score range [{adjusted_score.min():.4f}, {adjusted_score.max():.4f}], "
            f"mean={adjusted_score.mean():.4f}"
        )
        return result

    def get_adjustment_details(self) -> dict[str, pd.Series]:
        return self._adjustment_details

    def save_results(self, result_df: pd.DataFrame) -> None:
        output_path = self.settings.outputs_dir / "context_adjusted_scores.parquet"
        self.settings.outputs_dir.mkdir(parents=True, exist_ok=True)
        result_df.to_parquet(output_path, index=False)
        logger.info(f"Saved context-adjusted scores to {output_path}")

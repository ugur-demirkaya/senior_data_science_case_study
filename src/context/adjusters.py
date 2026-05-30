from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from loguru import logger


class BaseAdjuster(ABC):
    @abstractmethod
    def adjust(self, df: pd.DataFrame) -> pd.Series:
        pass

    @abstractmethod
    def name(self) -> str:
        pass

    def explain(self, df: pd.DataFrame, adjustments: pd.Series) -> pd.Series:
        explanations = pd.Series("", index=df.index)
        flagged = adjustments != 0.0
        if flagged.any():
            values = adjustments[flagged].round(3)
            explanations[flagged] = values.apply(lambda v: f"{self.name()}: adj={v}")
        return explanations


class BusinessHoursAdjuster(BaseAdjuster):
    def __init__(self, boost: float = 0.10):
        self.boost = boost

    def name(self) -> str:
        return "business_hours"

    def adjust(self, df: pd.DataFrame) -> pd.Series:
        adjustment = pd.Series(0.0, index=df.index)
        if "is_business_hours" not in df.columns:
            return adjustment

        out_of_hours = df["is_business_hours"] == 0
        adjustment[out_of_hours] = self.boost

        night_mask = df.get("is_night", pd.Series(0, index=df.index)) == 1
        adjustment[night_mask] = self.boost * 1.5

        logger.info(
            f"BusinessHoursAdjuster: {out_of_hours.sum()} out-of-hours (+{self.boost}), "
            f"{night_mask.sum()} night (+{self.boost * 1.5})"
        )
        return adjustment


class WeekendAdjuster(BaseAdjuster):
    def __init__(self, boost: float = 0.05):
        self.boost = boost

    def name(self) -> str:
        return "weekend"

    def adjust(self, df: pd.DataFrame) -> pd.Series:
        adjustment = pd.Series(0.0, index=df.index)
        if "is_weekend" not in df.columns or "TransactionAmt" not in df.columns:
            return adjustment

        median_amt = df["TransactionAmt"].median()
        weekend_high = (df["is_weekend"] == 1) & (df["TransactionAmt"] > median_amt)
        adjustment[weekend_high] = self.boost

        logger.info(
            f"WeekendAdjuster: {weekend_high.sum()} weekend+high_amount (+{self.boost})"
        )
        return adjustment


class TrustedEntityAdjuster(BaseAdjuster):
    def __init__(self, discount: float = -0.15, min_count: int = 50):
        self.discount = discount
        self.min_count = min_count

    def name(self) -> str:
        return "trusted_entity"

    def adjust(self, df: pd.DataFrame) -> pd.Series:
        adjustment = pd.Series(0.0, index=df.index)
        if "is_trusted_user" not in df.columns:
            return adjustment

        trusted = df["is_trusted_user"] == 1
        adjustment[trusted] = self.discount

        logger.info(
            f"TrustedEntityAdjuster: {trusted.sum()} trusted users ({self.discount})"
        )
        return adjustment


class HighVolumeAdjuster(BaseAdjuster):
    def __init__(self, discount: float = -0.10, min_count: int = 100):
        self.discount = discount
        self.min_count = min_count

    def name(self) -> str:
        return "high_volume"

    def adjust(self, df: pd.DataFrame) -> pd.Series:
        adjustment = pd.Series(0.0, index=df.index)
        if "is_high_volume_user" not in df.columns:
            return adjustment

        high_vol = df["is_high_volume_user"] == 1
        adjustment[high_vol] = self.discount

        logger.info(
            f"HighVolumeAdjuster: {high_vol.sum()} high volume users ({self.discount})"
        )
        return adjustment


class VelocityAdjuster(BaseAdjuster):
    def __init__(self, boost: float = 0.20, threshold_seconds: float = 300):
        self.boost = boost
        self.threshold_seconds = threshold_seconds

    def name(self) -> str:
        return "velocity"

    def adjust(self, df: pd.DataFrame) -> pd.Series:
        adjustment = pd.Series(0.0, index=df.index)
        if "time_since_last_txn" not in df.columns:
            return adjustment

        fast = (df["time_since_last_txn"] > 0) & (df["time_since_last_txn"] < self.threshold_seconds)
        adjustment[fast] = self.boost

        very_fast = (df["time_since_last_txn"] > 0) & (df["time_since_last_txn"] < 60)
        adjustment[very_fast] = self.boost * 1.5

        logger.info(
            f"VelocityAdjuster: {fast.sum()} fast (<{self.threshold_seconds}s +{self.boost}), "
            f"{very_fast.sum()} very_fast (<60s +{self.boost * 1.5})"
        )
        return adjustment


class AmountDeviationAdjuster(BaseAdjuster):
    def __init__(self, boost: float = 0.15, high_boost: float = 0.25):
        self.boost = boost
        self.high_boost = high_boost

    def name(self) -> str:
        return "amount_deviation"

    def adjust(self, df: pd.DataFrame) -> pd.Series:
        adjustment = pd.Series(0.0, index=df.index)

        if "amount_deviation_10x" in df.columns:
            extreme = df["amount_deviation_10x"] == 1
            adjustment[extreme] = self.high_boost
        elif "amount_ratio_to_mean" in df.columns:
            extreme = df["amount_ratio_to_mean"] > 10
            adjustment[extreme] = self.high_boost

        if "amount_deviation_5x" in df.columns:
            high = (df["amount_deviation_5x"] == 1) & (adjustment == 0)
            adjustment[high] = self.boost
        elif "amount_ratio_to_mean" in df.columns:
            high = (df["amount_ratio_to_mean"] > 5) & (adjustment == 0)
            adjustment[high] = self.boost

        n_high = (adjustment == self.boost).sum()
        n_extreme = (adjustment == self.high_boost).sum()
        logger.info(
            f"AmountDeviationAdjuster: {n_high} 5x (+{self.boost}), {n_extreme} 10x (+{self.high_boost})"
        )
        return adjustment

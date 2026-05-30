import pandas as pd
import numpy as np
from loguru import logger
from typing import Any


class FeatureEngineer:
    def __init__(self, settings: Any):
        self.settings = settings

    def build_all(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Starting feature engineering on shape={df.shape}")
        df = df.copy()

        df = self.temporal_features(df)
        df = self.entity_features(df)
        df = self.relational_features(df)
        df = self.context_features(df)

        logger.info(f"Feature engineering complete. Shape={df.shape}")
        return df

    def temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        dt_col = "TransactionDT"
        if dt_col not in df.columns:
            logger.warning("TransactionDT not found, skipping temporal features")
            return df

        seconds_per_day = 86400
        df["txn_day"] = df[dt_col] // seconds_per_day
        df["txn_hour"] = (df[dt_col] % seconds_per_day) // 3600
        df["day_of_week"] = df["txn_day"] % 7
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_night"] = ((df["txn_hour"] >= 22) | (df["txn_hour"] <= 5)).astype(int)
        df["is_business_hours"] = ((df["txn_hour"] >= 9) & (df["txn_hour"] <= 18)).astype(int)

        df = df.sort_values(["card1", dt_col])
        df["time_since_last_txn"] = df.groupby("card1")[dt_col].diff()
        df["time_since_last_txn"] = df["time_since_last_txn"].fillna(-1)

        df["txn_count_prior"] = df.groupby("card1").cumcount()

        logger.info(f"Temporal features added. New shape={df.shape}")
        return df

    def entity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        entity_col = "card1"
        amt_col = "TransactionAmt"

        if entity_col not in df.columns or amt_col not in df.columns:
            logger.warning("Required columns not found, skipping entity features")
            return df

        df = df.sort_values([entity_col, "TransactionDT"])

        df["user_expanding_mean"] = df.groupby(entity_col)[amt_col].transform(
            lambda x: x.shift(1).expanding(min_periods=1).mean()
        )
        df["user_expanding_std"] = df.groupby(entity_col)[amt_col].transform(
            lambda x: x.shift(1).expanding(min_periods=1).std()
        )
        df["user_expanding_median"] = df.groupby(entity_col)[amt_col].transform(
            lambda x: x.shift(1).expanding(min_periods=1).median()
        )
        df["user_expanding_count"] = df.groupby(entity_col)[amt_col].transform(
            lambda x: x.shift(1).expanding(min_periods=1).count()
        )

        df["user_expanding_mean"] = df["user_expanding_mean"].fillna(df[amt_col])
        df["user_expanding_std"] = df["user_expanding_std"].fillna(0)
        df["user_expanding_median"] = df["user_expanding_median"].fillna(df[amt_col])
        df["user_expanding_count"] = df["user_expanding_count"].fillna(0).astype(int)

        df["amount_zscore"] = (df[amt_col] - df["user_expanding_mean"]) / (df["user_expanding_std"] + 1e-6)
        df["amount_ratio_to_mean"] = df[amt_col] / (df["user_expanding_mean"] + 1e-6)
        df["user_amount_cv"] = df["user_expanding_std"] / (df["user_expanding_mean"] + 1e-6)

        df["amount_deviation_5x"] = (df["amount_ratio_to_mean"] > 5).astype(int)
        df["amount_deviation_10x"] = (df["amount_ratio_to_mean"] > 10).astype(int)

        logger.info(f"Entity features added. New shape={df.shape}")
        return df

    def relational_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "card1" in df.columns and "addr1" in df.columns:
            card_addr_freq_map = (
                df.groupby(["card1", "addr1"]).size().reset_index(name="card_addr_freq")
            )
            df = df.merge(card_addr_freq_map, on=["card1", "addr1"], how="left")

            card_n_addr_map = (
                df.groupby("card1")["addr1"].nunique().reset_index(name="card_n_addr")
            )
            df = df.merge(card_n_addr_map, on="card1", how="left")

        if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
            df["email_domain_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype(int)
            df["email_provider_match"] = (
                df["P_emaildomain"].str.split(".", n=1).str[-1]
                == df["R_emaildomain"].str.split(".", n=1).str[-1]
            ).astype(int)

        if "card4" in df.columns and "addr2" in df.columns:
            country_card_freq_map = (
                df.groupby(["card4", "addr2"]).size().reset_index(name="country_card_freq")
            )
            df = df.merge(country_card_freq_map, on=["card4", "addr2"], how="left")

        if "DeviceType" in df.columns and "card1" in df.columns:
            device_n_map = (
                df.groupby("card1")["DeviceType"].nunique().reset_index(name="user_n_device_types")
            )
            df = df.merge(device_n_map, on="card1", how="left")

        c_cols = [c for c in df.columns if c.startswith("C") and len(c) < 4]
        if c_cols:
            df["c_cols_sum"] = df[c_cols].sum(axis=1)
            df["c_cols_mean"] = df[c_cols].mean(axis=1)
            df["c_cols_std"] = df[c_cols].std(axis=1)

        d_cols = [c for c in df.columns if c.startswith("D") and len(c) < 4]
        if d_cols:
            df["d_cols_null_count"] = df[d_cols].isnull().sum(axis=1)
            df["d_cols_mean"] = df[d_cols].mean(axis=1)

        m_cols = [c for c in df.columns if c.startswith("M") and len(c) < 3]
        if m_cols:
            df["m_cols_match_count"] = df[m_cols].apply(
                lambda row: sum(1 for v in row if v == "T"), axis=1
            )

        logger.info(f"Relational features added. New shape={df.shape}")
        return df

    def context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        amt_col = "TransactionAmt"

        if "user_expanding_count" in df.columns:
            df["is_trusted_user"] = (df["user_expanding_count"] > 50).astype(int)
            df["is_high_volume_user"] = (df["user_expanding_count"] > 100).astype(int)

        if "addr2" in df.columns:
            domestic_freq = df["addr2"].value_counts(normalize=True)
            df["geo_risk_score"] = df["addr2"].map(1 - domestic_freq).fillna(0)
            df["is_foreign"] = (df["addr2"] != 87).astype(int)

        if "ProductCD" in df.columns:
            product_counts = df["ProductCD"].value_counts(normalize=True)
            df["product_rarity"] = df["ProductCD"].map(1 - product_counts).fillna(0)

        if "is_night" in df.columns and amt_col in df.columns:
            df["night_high_amount"] = (
                (df["is_night"] == 1) & (df[amt_col] > df[amt_col].median())
            ).astype(int)

        if "is_weekend" in df.columns and amt_col in df.columns:
            df["weekend_high_amount"] = (
                (df["is_weekend"] == 1) & (df[amt_col] > df[amt_col].median())
            ).astype(int)

        logger.info(f"Context features added. New shape={df.shape}")
        return df

    def save_features(self, df: pd.DataFrame) -> None:
        output_path = self.settings.processed_dir / "featured_data.parquet"
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved featured data to {output_path}")

    def load_features(self) -> pd.DataFrame:
        path = self.settings.processed_dir / "featured_data.parquet"
        if path.exists():
            logger.info(f"Loading featured data from {path}")
            return pd.read_parquet(path)
        raise FileNotFoundError(f"Featured data not found at {path}")

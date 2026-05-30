import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
from typing import Any


class DataLoader:
    def __init__(self, settings: Any):
        self.settings = settings
        self.data_dir = settings.data_dir
        self.processed_dir = settings.processed_dir
        self.sample_size = settings.sample_size
        self._df: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        if self._df is not None:
            return self._df

        transaction_path = self.data_dir / "train_transaction.csv"
        identity_path = self.data_dir / "train_identity.csv"

        logger.info(f"Loading transaction data from {transaction_path}")
        transaction = pd.read_csv(transaction_path)

        if self.sample_size and self.sample_size < len(transaction):
            logger.info(f"Sampling {self.sample_size} rows from transaction data")
            transaction = transaction.sample(n=self.sample_size, random_state=42)

        logger.info(f"Transaction shape: {transaction.shape}")

        logger.info(f"Loading identity data from {identity_path}")
        identity = pd.read_csv(identity_path)
        logger.info(f"Identity shape: {identity.shape}")

        self._df = self._merge(transaction, identity)
        logger.info(f"Merged dataset shape: {self._df.shape}")

        self._save_processed(self._df)

        return self._df

    def _merge(self, transaction: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
        merged = transaction.merge(identity, on="TransactionID", how="left")
        merge_ratio = len(merged) - len(transaction)
        logger.info(f"Merge result: {len(transaction)} transactions, {len(identity)} identities, {merge_ratio} rows affected")
        return merged

    def _save_processed(self, df: pd.DataFrame) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.processed_dir / "merged_data.parquet"
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved merged data to {output_path}")

    def load_processed(self) -> pd.DataFrame:
        path = self.processed_dir / "merged_data.parquet"
        if path.exists():
            logger.info(f"Loading processed data from {path}")
            self._df = pd.read_parquet(path)
            return self._df
        return self.load()

    def analyze_null(self, df: pd.DataFrame) -> pd.DataFrame:
        null_counts = df.isnull().sum()
        null_ratios = null_counts / len(df)
        result = pd.DataFrame({
            "column": df.columns,
            "null_count": null_counts.values,
            "null_ratio": null_ratios.values,
        })
        result = result.sort_values("null_ratio", ascending=False).reset_index(drop=True)
        logger.info(f"Null analysis: {len(result[result.null_ratio > 0.5])} columns with >50% nulls")
        return result

    def infer_types(self, df: pd.DataFrame) -> dict[str, str]:
        type_map = {}
        for col in df.columns:
            dtype = df[col].dtype
            if pd.api.types.is_numeric_dtype(dtype):
                n_unique = df[col].nunique()
                if n_unique <= 20 and df[col].notna().sum() > 0:
                    type_map[col] = "categorical_numeric"
                else:
                    type_map[col] = "numeric"
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                type_map[col] = "datetime"
            elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
                type_map[col] = "categorical"
            else:
                type_map[col] = "other"

        numeric_count = sum(1 for v in type_map.values() if v == "numeric")
        cat_count = sum(1 for v in type_map.values() if v in ("categorical", "categorical_numeric"))
        logger.info(f"Type inference: {numeric_count} numeric, {cat_count} categorical, columns={len(type_map)}")
        return type_map

    def analyze_cardinality(self, df: pd.DataFrame, type_map: dict[str, str]) -> pd.DataFrame:
        cat_cols = [col for col, t in type_map.items() if t in ("categorical", "categorical_numeric")]
        records = []
        for col in cat_cols:
            n_unique = df[col].nunique()
            records.append({
                "column": col,
                "n_unique": n_unique,
                "high_cardinality": n_unique > 100,
            })
        result = pd.DataFrame(records).sort_values("n_unique", ascending=False).reset_index(drop=True)
        high_card = len(result[result.high_cardinality])
        logger.info(f"Cardinality analysis: {high_card} high cardinality columns among {len(cat_cols)} categorical")
        return result

    def quality_report(self, df: pd.DataFrame) -> dict:
        type_map = self.infer_types(df)
        null_analysis = self.analyze_null(df)
        cardinality = self.analyze_cardinality(df, type_map)

        report = {
            "shape": df.shape,
            "total_nulls": int(df.isnull().sum().sum()),
            "columns_with_nulls": int((df.isnull().sum() > 0).sum()),
            "high_null_columns": int((null_analysis.null_ratio > 0.5).sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "type_distribution": {t: list(type_map.values()).count(t) for t in set(type_map.values())},
            "high_cardinality_columns": cardinality[cardinality.high_cardinality]["column"].tolist(),
            "null_analysis": null_analysis,
            "cardinality_analysis": cardinality,
        }
        logger.info(f"Quality report: shape={df.shape}, nulls={report['columns_with_nulls']} cols, dupes={report['duplicate_rows']}")
        return report

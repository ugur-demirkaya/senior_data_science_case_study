import pandas as pd
import numpy as np
from loguru import logger
from typing import Any
from scipy import stats


class DataProfiler:
    def __init__(self, settings: Any):
        self.settings = settings
        self.outputs_dir = settings.outputs_dir

    def separate_columns(self, df: pd.DataFrame) -> dict[str, list[str]]:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
        dt_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        result = {"numeric": numeric_cols, "categorical": cat_cols, "datetime": dt_cols}
        logger.info(f"Column separation: {len(numeric_cols)} numeric, {len(cat_cols)} categorical, {len(dt_cols)} datetime")
        return result

    def null_ratio_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        null_ratios = df.isnull().mean().sort_values(ascending=False)
        result = pd.DataFrame({
            "column": null_ratios.index,
            "null_ratio": null_ratios.values,
            "non_null_count": df.notnull().sum().reindex(null_ratios.index).values,
        }).reset_index(drop=True)
        return result

    def outlier_analysis(self, df: pd.DataFrame, numeric_cols: list[str] | None = None) -> pd.DataFrame:
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        records = []
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            iqr_lower = q1 - 1.5 * iqr
            iqr_upper = q3 + 1.5 * iqr
            iqr_outliers = ((series < iqr_lower) | (series > iqr_upper)).sum()

            z_scores = np.abs(stats.zscore(series, nan_policy="omit"))
            z_outliers = (z_scores > 3).sum()

            records.append({
                "column": col,
                "mean": series.mean(),
                "std": series.std(),
                "q1": q1,
                "median": series.median(),
                "q3": q3,
                "iqr": iqr,
                "iqr_outlier_count": int(iqr_outliers),
                "iqr_outlier_ratio": iqr_outliers / len(series),
                "z_outlier_count": int(z_outliers),
                "z_outlier_ratio": z_outliers / len(series),
            })

        result = pd.DataFrame(records).sort_values("iqr_outlier_ratio", ascending=False).reset_index(drop=True)
        logger.info(f"Outlier analysis: {len(result)} numeric columns analyzed")
        return result

    def distribution_analysis(self, df: pd.DataFrame, numeric_cols: list[str] | None = None) -> pd.DataFrame:
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        records = []
        for col in numeric_cols[:50]:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            skewness = series.skew()
            kurtosis_val = series.kurtosis()
            if abs(skewness) > 1:
                dist_type = "highly_skewed"
            elif abs(skewness) > 0.5:
                dist_type = "moderately_skewed"
            else:
                dist_type = "approximately_normal"

            records.append({
                "column": col,
                "skewness": skewness,
                "kurtosis": kurtosis_val,
                "distribution_type": dist_type,
                "min": series.min(),
                "max": series.max(),
            })

        result = pd.DataFrame(records).reset_index(drop=True)
        logger.info(f"Distribution analysis: {len(result)} columns analyzed")
        return result

    def rare_categorical_analysis(self, df: pd.DataFrame, cat_cols: list[str] | None = None, threshold: float = 0.01) -> pd.DataFrame:
        if cat_cols is None:
            cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

        records = []
        for col in cat_cols:
            value_counts = df[col].value_counts(normalize=True)
            rare_values = value_counts[value_counts < threshold]
            if len(rare_values) > 0:
                records.append({
                    "column": col,
                    "n_unique": df[col].nunique(),
                    "n_rare_categories": len(rare_values),
                    "rare_ratio": rare_values.sum(),
                    "rare_values": rare_values.index.tolist()[:10],
                })

        result = pd.DataFrame(records).sort_values("rare_ratio", ascending=False).reset_index(drop=True)
        logger.info(f"Rare categorical analysis: {len(result)} columns with rare categories")
        return result

    def column_relationships(self, df: pd.DataFrame, numeric_cols: list[str] | None = None, threshold: float = 0.7) -> pd.DataFrame:
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) > 100:
            logger.info(f"Too many numeric columns ({len(numeric_cols)}), sampling top 50 by variance")
            variances = df[numeric_cols].var().sort_values(ascending=False)
            numeric_cols = variances.head(50).index.tolist()

        corr_matrix = df[numeric_cols].corr().abs()

        records = []
        cols = corr_matrix.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                corr_val = corr_matrix.iloc[i, j]
                if corr_val > threshold:
                    records.append({
                        "column_1": cols[i],
                        "column_2": cols[j],
                        "correlation": corr_val,
                    })

        result = pd.DataFrame(records).sort_values("correlation", ascending=False).reset_index(drop=True)
        logger.info(f"Column relationships: {len(result)} pairs with correlation > {threshold}")
        return result

    def entity_behavior_patterns(self, df: pd.DataFrame, entity_col: str = "card1", target_col: str = "isFraud") -> pd.DataFrame:
        if entity_col not in df.columns:
            logger.warning(f"Entity column {entity_col} not found")
            return pd.DataFrame()

        entity_stats = df.groupby(entity_col).agg(
            transaction_count=(entity_col, "size"),
            fraud_count=(target_col, "sum") if target_col in df.columns else (entity_col, "size"),
            mean_amount=("TransactionAmt", "mean") if "TransactionAmt" in df.columns else (entity_col, "size"),
        ).reset_index()

        if target_col in df.columns:
            entity_stats["fraud_rate"] = entity_stats["fraud_count"] / entity_stats["transaction_count"]

        entity_stats = entity_stats.sort_values("transaction_count", ascending=False).reset_index(drop=True)
        logger.info(f"Entity behavior: {len(entity_stats)} unique entities in {entity_col}")
        return entity_stats

    def full_profile(self, df: pd.DataFrame) -> dict:
        logger.info("Starting full data profiling...")

        col_types = self.separate_columns(df)
        null_ratios = self.null_ratio_analysis(df)
        outliers = self.outlier_analysis(df, col_types["numeric"])
        distributions = self.distribution_analysis(df, col_types["numeric"])
        rare_cats = self.rare_categorical_analysis(df, col_types["categorical"])
        relationships = self.column_relationships(df, col_types["numeric"])
        entity_patterns = self.entity_behavior_patterns(df)

        profile = {
            "shape": df.shape,
            "column_types": {k: len(v) for k, v in col_types.items()},
            "null_ratios": null_ratios,
            "outliers": outliers,
            "distributions": distributions,
            "rare_categories": rare_cats,
            "column_relationships": relationships,
            "entity_patterns": entity_patterns,
        }

        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        for key in ["null_ratios", "outliers", "distributions", "rare_categories", "column_relationships", "entity_patterns"]:
            if isinstance(profile[key], pd.DataFrame) and not profile[key].empty:
                path = self.outputs_dir / f"profile_{key}.csv"
                profile[key].to_csv(path, index=False)
                logger.info(f"Saved {key} to {path}")

        logger.info("Full profiling complete")
        return profile

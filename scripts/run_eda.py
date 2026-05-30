import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.container import Container

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def run_eda():
    container = Container()
    loader = container.data_loader()
    profiler = container.data_profiler()

    df = loader.load()
    print(f"Dataset shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())

    report = loader.quality_report(df)
    print(f"\n=== Quality Report ===")
    print(f"Shape: {report['shape']}")
    print(f"Columns with nulls: {report['columns_with_nulls']}")
    print(f"High null columns (>50%): {report['high_null_columns']}")
    print(f"Duplicate rows: {report['duplicate_rows']}")
    print(f"Type distribution: {report['type_distribution']}")
    print(f"High cardinality columns: {report['high_cardinality_columns']}")

    outputs = loader.settings.outputs_dir
    outputs.mkdir(parents=True, exist_ok=True)

    null_df = report["null_analysis"]
    high_null = null_df[null_df.null_ratio > 0].head(30)
    if not high_null.empty:
        fig, ax = plt.subplots(figsize=(14, 8))
        high_null.sort_values("null_ratio").plot.barh(x="column", y="null_ratio", ax=ax)
        ax.set_title("Top 30 Columns by Null Ratio")
        ax.set_xlabel("Null Ratio")
        plt.tight_layout()
        plt.savefig(outputs / "null_ratios.png", dpi=150)
        plt.close()
        print("Saved null_ratios.png")

    if "isFraud" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fraud_counts = df["isFraud"].value_counts()
        fraud_counts.plot.bar(ax=axes[0], color=["steelblue", "coral"])
        axes[0].set_title("Fraud Distribution (Count)")
        axes[0].set_xlabel("isFraud")

        fraud_pct = df["isFraud"].value_counts(normalize=True) * 100
        fraud_pct.plot.bar(ax=axes[1], color=["steelblue", "coral"])
        axes[1].set_title("Fraud Distribution (%)")
        axes[1].set_xlabel("isFraud")
        axes[1].set_ylabel("%")
        plt.tight_layout()
        plt.savefig(outputs / "fraud_distribution.png", dpi=150)
        plt.close()
        print("Saved fraud_distribution.png")

    if "TransactionAmt" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        df["TransactionAmt"].hist(bins=100, ax=axes[0])
        axes[0].set_title("Transaction Amount Distribution")
        axes[0].set_xlabel("Amount")

        np.log1p(df["TransactionAmt"]).hist(bins=100, ax=axes[1])
        axes[1].set_title("Log Transaction Amount Distribution")
        axes[1].set_xlabel("Log Amount")
        plt.tight_layout()
        plt.savefig(outputs / "transaction_amount.png", dpi=150)
        plt.close()
        print("Saved transaction_amount.png")

    profile = profiler.full_profile(df)
    print("\n=== Full Profile Summary ===")
    print(f"Column types: {profile['column_types']}")
    print(f"Outlier analysis: {len(profile['outliers'])} columns analyzed")
    print(f"Rare categories: {len(profile['rare_categories'])} columns with rare values")
    print(f"High correlations: {len(profile['column_relationships'])} pairs")

    if not profile["outliers"].empty:
        top_outliers = profile["outliers"].head(20)
        fig, ax = plt.subplots(figsize=(14, 8))
        top_outliers.sort_values("iqr_outlier_ratio").plot.barh(x="column", y="iqr_outlier_ratio", ax=ax)
        ax.set_title("Top 20 Columns by Outlier Ratio (IQR)")
        ax.set_xlabel("Outlier Ratio")
        plt.tight_layout()
        plt.savefig(outputs / "outlier_ratios.png", dpi=150)
        plt.close()
        print("Saved outlier_ratios.png")

    print("\nEDA complete. All outputs saved to:", outputs)


if __name__ == "__main__":
    run_eda()

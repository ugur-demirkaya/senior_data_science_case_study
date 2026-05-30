import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    roc_auc_score, PrecisionRecallDisplay
)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

print("=" * 60)
print("  HUCRE 11: ROC VE PR EGILERI")
print("=" * 60)

print("\nVeri yukleniyor...")
featured = pd.read_parquet(DATA_DIR / "processed" / "featured_data.parquet")
anomaly = pd.read_parquet(DATA_DIR / "outputs" / "anomaly_scores.parquet")
context = pd.read_parquet(DATA_DIR / "outputs" / "context_adjusted_scores.parquet")
rules = pd.read_parquet(DATA_DIR / "outputs" / "rule_evaluation.parquet")

cutoff = featured["TransactionDT"].quantile(0.8)
test_mask = featured["TransactionDT"] > cutoff
y_test = featured.loc[test_mask, "isFraud"].values

print(f"Test set: {len(y_test)} islem, Fraud: {y_test.mean()*100:.2f}%")

# --- Katman skorlarini topla ---
layers = {}

for col, label in [
    ("anomaly_column", "Column (IF)"),
    ("anomaly_multivariate", "Multivariate (IF)"),
    ("anomaly_entity", "Entity (IF)"),
    ("anomaly_temporal", "Temporal (IF)"),
]:
    if col in anomaly.columns:
        layers[label] = anomaly.loc[test_mask.values, col].values

if "anomaly_supervized" in anomaly.columns:
    layers["Supervized (XGBoost)"] = anomaly.loc[test_mask.values, "anomaly_supervized"].values

# Context-adjusted score
if "anomaly_score_adjusted" in context.columns:
    layers["Context-Adjusted Score"] = context.loc[test_mask.values, "anomaly_score_adjusted"].values

# Rule-adjusted final score
if "anomaly_score_final" in rules.columns:
    layers["Rule-Adjusted Final Score"] = rules.loc[test_mask.values, "anomaly_score_final"].values

print(f"\n{len(layers)} katman skoru bulundu:")
for name, scores in layers.items():
    ap = average_precision_score(y_test, scores)
    auc_val = roc_auc_score(y_test, scores)
    print(f"  {name:<25} AP={ap:.4f} AUC={auc_val:.4f}")

# --- Hesaplamalar ---
results = []
for name, scores in layers.items():
    fpr, tpr, _ = roc_curve(y_test, scores)
    prec, rec, _ = precision_recall_curve(y_test, scores)
    ap = average_precision_score(y_test, scores)
    auc_val = roc_auc_score(y_test, scores)
    results.append({
        "layer": name,
        "AP": ap,
        "AUC_ROC": auc_val,
        "fpr": fpr,
        "tpr": tpr,
        "precision": prec,
        "recall": rec,
    })

# ========================================
# GRAFIK 1: ROC Egrileri (tum katmanlar)
# ========================================
print("\nROC egrileri ciziliyor...")

fig, ax = plt.subplots(figsize=(10, 8))

colors = {
    "Column (IF)": "#8ecae6",
    "Multivariate (IF)": "#219ebc",
    "Entity (IF)": "#fb8500",
    "Temporal (IF)": "#ffb703",
    "Supervized (XGBoost)": "#e63946",
    "Context-Adjusted Score": "#6a040f",
    "Rule-Adjusted Final Score": "#370617",
}

for r in results:
    c = colors.get(r["layer"], "#999999")
    lw = 2.5 if "Supervized" in r["layer"] or "Final" in r["layer"] or "Rule" in r["layer"] else 1.5
    ls = "-" if "Supervized" in r["layer"] or "Final" in r["layer"] or "Rule" in r["layer"] else "--"
    ax.plot(r["fpr"], r["tpr"], color=c, lw=lw, ls=ls,
            label=f'{r["layer"]} (AUC={r["AUC_ROC"]:.3f})')

ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC=0.500)")
ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
ax.set_title("ROC Egrileri — Tum Katmanlar (Test Set)", fontsize=14, fontweight="bold")
ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.01])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curves_all_layers.png", dpi=150, bbox_inches="tight")
plt.close()
print("  roc_curves_all_layers.png kaydedildi")

# ========================================
# GRAFIK 2: PR Egrileri (tum katmanlar)
# ========================================
print("PR egrileri ciziliyor...")

fig, ax = plt.subplots(figsize=(10, 8))

for r in results:
    c = colors.get(r["layer"], "#999999")
    lw = 2.5 if "Supervized" in r["layer"] or "Final" in r["layer"] or "Rule" in r["layer"] else 1.5
    ls = "-" if "Supervized" in r["layer"] or "Final" in r["layer"] or "Rule" in r["layer"] else "--"
    ax.plot(r["recall"], r["precision"], color=c, lw=lw, ls=ls,
            label=f'{r["layer"]} (AP={r["AP"]:.3f})')

baseline = y_test.mean()
ax.axhline(y=baseline, color="k", ls="--", lw=1, alpha=0.5,
           label=f"Baseline (fraud orani={baseline:.3f})")
ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Egrileri — Tum Katmanlar (Test Set)", fontsize=14, fontweight="bold")
ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([0, 1.01])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "pr_curves_all_layers.png", dpi=150, bbox_inches="tight")
plt.close()
print("  pr_curves_all_layers.png kaydedildi")

# ========================================
# GRAFIK 3: ROC vs PR karsilastirma (Supervized ve Final)
# ========================================
print("ROC vs PR karsilastirma ciziliyor...")

key_layers = ["Supervized (XGBoost)", "Context-Adjusted Score", "Rule-Adjusted Final Score"]
key_results = [r for r in results if r["layer"] in key_layers]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# ROC
for r in key_results:
    c = colors.get(r["layer"], "#999999")
    axes[0].plot(r["fpr"], r["tpr"], color=c, lw=2.5,
                 label=f'{r["layer"]} (AUC={r["AUC_ROC"]:.3f})')
axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
axes[0].set_xlabel("FPR", fontsize=12)
axes[0].set_ylabel("TPR (Recall)", fontsize=12)
axes[0].set_title("ROC — Temel Katmanlar", fontsize=13, fontweight="bold")
axes[0].legend(fontsize=9)

# PR
for r in key_results:
    c = colors.get(r["layer"], "#999999")
    axes[1].plot(r["recall"], r["precision"], color=c, lw=2.5,
                 label=f'{r["layer"]} (AP={r["AP"]:.3f})')
axes[1].axhline(y=baseline, color="k", ls="--", lw=1, alpha=0.5)
axes[1].set_xlabel("Recall", fontsize=12)
axes[1].set_ylabel("Precision", fontsize=12)
axes[1].set_title("Precision-Recall — Temel Katmanlar", fontsize=13, fontweight="bold")
axes[1].legend(fontsize=9)
axes[1].set_ylim([0, 1.01])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_vs_pr_key_layers.png", dpi=150, bbox_inches="tight")
plt.close()
print("  roc_vs_pr_key_layers.png kaydedildi")

# ========================================
# GRAFIK 4: Unsupervised katmanlar detayli PR
# ========================================
print("Unsupervised detayli PR ciziliyor...")

unsup_layers = ["Column (IF)", "Multivariate (IF)", "Entity (IF)", "Temporal (IF)"]
unsup_results = [r for r in results if r["layer"] in unsup_layers]

fig, ax = plt.subplots(figsize=(10, 8))

for r in unsup_results:
    c = colors.get(r["layer"], "#999999")
    ax.plot(r["recall"], r["precision"], color=c, lw=2,
            label=f'{r["layer"]} (AP={r["AP"]:.3f})')

ax.axhline(y=baseline, color="k", ls="--", lw=1, alpha=0.5,
           label=f"Baseline={baseline:.3f}")
ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("PR Egrileri — Unsupervised Katmanlar (Test Set)", fontsize=13, fontweight="bold")
ax.legend(fontsize=10, loc="upper right")
ax.set_ylim([0, 0.5])
ax.set_xlim([-0.01, 1.01])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "pr_curves_unsupervised.png", dpi=150, bbox_inches="tight")
plt.close()
print("  pr_curves_unsupervised.png kaydedildi")

# ========================================
# SONUCLARI KAYDET
# ========================================
summary = []
for r in results:
    summary.append({
        "layer": r["layer"],
        "AP": r["AP"],
        "AUC_ROC": r["AUC_ROC"],
    })

summary_df = pd.DataFrame(summary).sort_values("AP", ascending=False)
summary_df.to_csv(OUTPUT_DIR / "roc_pr_summary.csv", index=False)
print(f"\nroc_pr_summary.csv kaydedildi")

print("\n" + "=" * 60)
print("  OZET")
print("=" * 60)
print(f"\n  {'Katman':<28} {'AP':>8} {'AUC-ROC':>8}")
print("  " + "-" * 46)
for _, row in summary_df.iterrows():
    marker = " <<<" if row["AP"] == summary_df["AP"].max() else ""
    print(f"  {row['layer']:<28} {row['AP']:>8.4f} {row['AUC_ROC']:>8.4f}{marker}")

print(f"\n  Baseline (fraud orani): {baseline:.4f}")
print(f"  AP > baseline demek: model en azindan fraud'u rastgeleden iyi siraliyor")
print(f"  Tum unsupervised katmanlar baseline'in biraz ustunde")
print(f"  Supervized katman baseline'in {summary_df.loc[summary_df['AP'].idxmax(), 'AP']/baseline:.1f}x ustunde")

print("\n" + "=" * 60)
print("  ROC VE PR EGILERI TAMAMLANDI!")
print("=" * 60)

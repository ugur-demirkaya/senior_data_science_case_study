import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, f1_score, precision_score, recall_score,
)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

print("=" * 60)
print("  HÜCRE 8: FINAL SCORE THRESHOLD ANALİZİ")
print("=" * 60)

# --- Veri Yükle ---
rules = pd.read_parquet(DATA_DIR / "outputs" / "rule_evaluation.parquet")
featured = pd.read_parquet(DATA_DIR / "processed" / "featured_data.parquet", columns=["TransactionID", "TransactionDT"])
anomaly = pd.read_parquet(DATA_DIR / "outputs" / "anomaly_scores.parquet")

merged = rules.merge(featured, on="TransactionID").merge(
    anomaly.drop(columns=[c for c in anomaly.columns if c.endswith("_normalized")], errors="ignore"),
    on="TransactionID",
    how="left",
)

y = merged["isFraud"].values
final_score = merged["anomaly_score_final"].values
adjusted_score = merged["anomaly_score_adjusted"].values
supervized_raw = merged["anomaly_supervized"].values if "anomaly_supervized" in merged.columns else None

# Time-based split
cutoff = merged["TransactionDT"].quantile(0.8)
test_mask = merged["TransactionDT"] > cutoff
train_mask = ~test_mask

y_test = y[test_mask.values]
final_test = final_score[test_mask.values]
adj_test = adjusted_score[test_mask.values]
sup_test = supervized_raw[test_mask.values] if supervized_raw is not None else None

print(f"Full set: {len(y)} rows, fraud={y.mean()*100:.2f}%")
print(f"Test set: {y_test.shape[0]} rows, fraud={y_test.mean()*100:.2f}%")

# ============================================
# 1. SKOR KALİTESİ — FULL vs TEST
# ============================================
print("\n" + "=" * 60)
print("  1. SKOR KALİTESİ KARŞILAŞTIRMA")
print("=" * 60)

for label, scores, y_true in [
    ("FULL final_score", final_score, y),
    ("TEST final_score", final_test, y_test),
    ("TEST adjusted", adj_test, y_test),
]:
    auc = roc_auc_score(y_true, scores)
    ap = average_precision_score(y_true, scores)
    print(f"  {label:<22} AUC={auc:.4f}  AP={ap:.4f}")

if sup_test is not None:
    print(f"  {'TEST supervized_raw':<22} AUC={roc_auc_score(y_test, sup_test):.4f}  AP={average_precision_score(y_test, sup_test):.4f}")

# ============================================
# 2. SCORE DAĞILIMI
# ============================================
print("\n" + "=" * 60)
print("  2. FINAL SCORE DAĞILIMI (TEST SET)")
print("=" * 60)

fraud_scores = final_test[y_test == 1]
normal_scores = final_test[y_test == 0]

print(f"  Fraud:   mean={fraud_scores.mean():.4f}  median={np.median(fraud_scores):.4f}  std={fraud_scores.std():.4f}")
print(f"  Normal:  mean={normal_scores.mean():.4f}  median={np.median(normal_scores):.4f}  std={normal_scores.std():.4f}")
print(f"  Separation: {fraud_scores.mean() - normal_scores.mean():+.4f}")

# ============================================
# 3. F1-OPTIMAL THRESHOLD
# ============================================
print("\n" + "=" * 60)
print("  3. F1-OPTIMAL THRESHOLD")
print("=" * 60)

precision, recall, thresholds = precision_recall_curve(y_test, final_test)
f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
best_idx = np.argmax(f1_scores)
best_f1_threshold = thresholds[best_idx]
best_f1 = f1_scores[best_idx]

print(f"  Threshold: {best_f1_threshold:.4f}")
print(f"  F1:        {best_f1:.4f}")
print(f"  Precision: {precision[best_idx]:.4f}")
print(f"  Recall:    {recall[best_idx]:.4f}")

y_pred_f1 = (final_test >= best_f1_threshold).astype(int)
tp = ((y_pred_f1 == 1) & (y_test == 1)).sum()
fp = ((y_pred_f1 == 1) & (y_test == 0)).sum()
fn = ((y_pred_f1 == 0) & (y_test == 1)).sum()
tn = ((y_pred_f1 == 0) & (y_test == 0)).sum()
print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")

# ============================================
# 4. COST-SENSITIVE THRESHOLD
# ============================================
print("\n" + "=" * 60)
print("  4. COST-SENSITIVE THRESHOLD")
print("=" * 60)

cost_results = []
for fn_cost, fp_cost in [(10, 1), (5, 1), (20, 1), (50, 1)]:
    best_cost = float("inf")
    best_thr = 0.5
    for thr in np.arange(0.01, 1.0, 0.01):
        y_pred = (final_test >= thr).astype(int)
        fn_count = int(((y_pred == 0) & (y_test == 1)).sum())
        fp_count = int(((y_pred == 1) & (y_test == 0)).sum())
        cost = fn_cost * fn_count + fp_cost * fp_count
        if cost < best_cost:
            best_cost = cost
            best_thr = thr

    y_pred_cost = (final_test >= best_thr).astype(int)
    p = precision_score(y_test, y_pred_cost, zero_division=0)
    r = recall_score(y_test, y_pred_cost, zero_division=0)
    f1 = f1_score(y_test, y_pred_cost)
    fn_c = int(((y_pred_cost == 0) & (y_test == 1)).sum())
    fp_c = int(((y_pred_cost == 1) & (y_test == 0)).sum())
    cost_results.append({
        "fn_cost": fn_cost, "fp_cost": fp_cost,
        "threshold": best_thr, "precision": p, "recall": r, "f1": f1,
        "fn": fn_c, "fp": fp_c, "total_cost": best_cost,
    })
    print(f"  FN:FP = {fn_cost}:{fp_cost}  =>  threshold={best_thr:.2f}  P={p:.4f}  R={r:.4f}  F1={f1:.4f}  FN={fn_c}  FP={fp_c}")

# ============================================
# 5. PRECISION@K — OPERASYONEL KAPASİTE
# ============================================
print("\n" + "=" * 60)
print("  5. PRECISION@K — OPERASYONEL SENARYOLAR")
print("=" * 60)

sorted_indices = np.argsort(-final_test)
sorted_y = y_test[sorted_indices]
sorted_scores = final_test[sorted_indices]

total_test = len(y_test)
total_fraud = int(y_test.sum())

print(f"  Toplam test işlemi: {total_test}")
print(f"  Toplam test fraud:  {total_fraud}")
print()
print(f"  {'K':>6} {'%ile':>6} {'Precision':>10} {'Recall':>8} {'Threshold':>10} {'TP':>6} {'FP':>6}")
print("  " + "-" * 55)

for k in [100, 200, 500, 1000, 2000, 5000, 10000]:
    if k > total_test:
        continue
    tp_k = sorted_y[:k].sum()
    fp_k = k - tp_k
    prec_k = tp_k / k
    rec_k = tp_k / total_fraud
    thr_k = sorted_scores[k - 1]
    pct = k / total_test * 100
    print(f"  {k:>6} {pct:>5.1f}% {prec_k:>10.4f} {rec_k:>8.4f} {thr_k:>10.4f} {tp_k:>6} {fp_k:>6}")

# ============================================
# 6. THRESHOLD DETAY TABLOSU
# ============================================
print("\n" + "=" * 60)
print("  6. THRESHOLD DETAY TABLOSU")
print("=" * 60)

print(f"  {'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'FN':>6} {'FP':>6} {'Cost(10:1)':>11}")
print("  " + "-" * 65)

key_thresholds = sorted(set(
    list(np.arange(0.05, 0.60, 0.05)) +
    [round(best_f1_threshold, 2), round(cost_results[0]["threshold"], 2)]
))

for thr in key_thresholds:
    y_pred = (final_test >= thr).astype(int)
    fn = int(((y_pred == 0) & (y_test == 1)).sum())
    fp = int(((y_pred == 1) & (y_test == 0)).sum())
    cost = 10 * fn + fp
    p = precision_score(y_test, y_pred, zero_division=0)
    r = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred)
    marker = ""
    if abs(thr - round(best_f1_threshold, 2)) < 0.005:
        marker = " ← F1-optimal"
    elif abs(thr - round(cost_results[0]["threshold"], 2)) < 0.005:
        marker = " ← Cost-optimal"
    print(f"  {thr:>10.2f} {p:>10.4f} {r:>8.4f} {f1:>8.4f} {fn:>6} {fp:>6} {cost:>11}{marker}")

# ============================================
# 7. GRAFİKLER
# ============================================
print("\n  Grafikler çiziliyor...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, final_test)
auc_val = roc_auc_score(y_test, final_test)
axes[0, 0].plot(fpr, tpr, "b-", linewidth=2, label=f"Final Score (AUC={auc_val:.4f})")
if sup_test is not None:
    fpr_s, tpr_s, _ = roc_curve(y_test, sup_test)
    auc_s = roc_auc_score(y_test, sup_test)
    axes[0, 0].plot(fpr_s, tpr_s, "r--", linewidth=2, label=f"Supervized Raw (AUC={auc_s:.4f})")
axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[0, 0].set_xlabel("False Positive Rate")
axes[0, 0].set_ylabel("True Positive Rate")
axes[0, 0].set_title("ROC Curve: Final Score vs Supervized Raw")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# PR Curve
axes[0, 1].plot(recall, precision, "b-", linewidth=2)
axes[0, 1].axvline(x=recall[best_idx], color="r", linestyle="--", label=f"F1-optimal (R={recall[best_idx]:.2f}, P={precision[best_idx]:.2f})")
axes[0, 1].set_xlabel("Recall")
axes[0, 1].set_ylabel("Precision")
axes[0, 1].set_title("Precision-Recall Curve (Final Score)")
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Score Distribution
axes[1, 0].hist(normal_scores, bins=50, alpha=0.6, label="Normal", density=True, color="blue")
axes[1, 0].hist(fraud_scores, bins=50, alpha=0.6, label="Fraud", density=True, color="red")
axes[1, 0].axvline(x=best_f1_threshold, color="green", linestyle="--", label=f"F1 threshold={best_f1_threshold:.2f}")
axes[1, 0].set_xlabel("Final Score")
axes[1, 0].set_ylabel("Density")
axes[1, 0].set_title("Score Distribution (Test Set)")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Precision@K
k_values = [100, 200, 500, 1000, 2000, 5000, 10000]
prec_at_k = []
rec_at_k = []
for k in k_values:
    if k <= total_test:
        tp_k = sorted_y[:k].sum()
        prec_at_k.append(tp_k / k)
        rec_at_k.append(tp_k / total_fraud)
    else:
        prec_at_k.append(np.nan)
        rec_at_k.append(np.nan)

ax1 = axes[1, 1]
ax2 = ax1.twinx()
x_pos = range(len(k_values))
bars = ax1.bar(x_pos, prec_at_k, alpha=0.6, color="blue", label="Precision@K")
ax2.plot(x_pos, rec_at_k, "r-o", linewidth=2, label="Recall@K")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([str(k) for k in k_values])
ax1.set_xlabel("K (top-K işaretlenen)")
ax1.set_ylabel("Precision", color="blue")
ax2.set_ylabel("Recall", color="red")
ax1.set_title("Precision@K ve Recall@K")
ax1.grid(True, alpha=0.3)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "final_score_threshold_analysis.png", dpi=150)
plt.close()
print(f"  final_score_threshold_analysis.png kaydedildi")

# ============================================
# 8. ÖZET RAPOR
# ============================================
print("\n" + "=" * 60)
print("  8. ÖZET — MÜLAKATTA SÖYLENECEK RAKAMLAR")
print("=" * 60)

print(f"""
  FINAL SCORE (5-katman + context + rules) — TEST SET SONUÇLARI:
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  
  AUC-ROC:           {roc_auc_score(y_test, final_test):.4f}
  AP (AUC-PR):       {average_precision_score(y_test, final_test):.4f}
  Separation:        {fraud_scores.mean() - normal_scores.mean():+.4f}
  
  F1-OPTIMAL:
    Threshold:       {best_f1_threshold:.4f}
    Recall:          {recall[best_idx]:.4f}  (%{recall[best_idx]*100:.1f} fraud yakalanıyor)
    Precision:       {precision[best_idx]:.4f}  (%{precision[best_idx]*100:.1f} işareti gerçekten fraud)
    F1:              {best_f1:.4f}
  
  COST-OPTIMAL (FN:FP = 10:1):
    Threshold:       {cost_results[0]['threshold']:.4f}
    Recall:          {cost_results[0]['recall']:.4f}  (%{cost_results[0]['recall']*100:.1f} fraud yakalanıyor)
    Precision:       {cost_results[0]['precision']:.4f}  (%{cost_results[0]['precision']*100:.1f} işareti gerçekten fraud)
  
  PRECISION@K (operasyonel):
    En şüpheli 500:  Precision={sorted_y[:500].sum()/500:.4f}  Recall={sorted_y[:500].sum()/total_fraud:.4f}
    En şüpheli 1000: Precision={sorted_y[:1000].sum()/1000:.4f}  Recall={sorted_y[:1000].sum()/total_fraud:.4f}
    En şüpheli 5000: Precision={sorted_y[:5000].sum()/5000:.4f}  Recall={sorted_y[:5000].sum()/total_fraud:.4f}
""")

# Kaydet
import pickle
with open(OUTPUT_DIR / "final_threshold_analysis.pkl", "wb") as f:
    pickle.dump({
        "f1_optimal_threshold": float(best_f1_threshold),
        "f1_score": float(best_f1),
        "cost_optimal_threshold": float(cost_results[0]["threshold"]),
        "cost_results": cost_results,
        "test_auc": float(roc_auc_score(y_test, final_test)),
        "test_ap": float(average_precision_score(y_test, final_test)),
        "separation": float(fraud_scores.mean() - normal_scores.mean()),
    }, f)

print("✅ Final score threshold analizi tamamlandı!")

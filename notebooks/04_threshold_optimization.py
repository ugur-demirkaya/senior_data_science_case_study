import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import pickle
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, f1_score, precision_score, recall_score

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"

print("=" * 60)
print("  HÜCRE 4: THRESHOLD OPTIMIZATION")
print("=" * 60)

# --- Veri Yükle ---
y_test = pd.read_parquet(OUTPUT_DIR / "y_test.parquet")['isFraud'].values

best_model = joblib.load(OUTPUT_DIR / "best_model.pkl")
X_test = pd.read_parquet(OUTPUT_DIR / "X_test.parquet")
test_pred = best_model.predict_proba(X_test)[:, 1]

from sklearn.metrics import roc_auc_score
print(f"Model: {type(best_model).__name__}")
test_auc = roc_auc_score(y_test, test_pred)
print(f"Test AUC: {test_auc:.4f}")

# --- Precision-Recall Curve ---
precision, recall, thresholds = precision_recall_curve(y_test, test_pred)
f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
best_f1 = f1_scores[best_idx]

print(f"\n--- Optimal F1 Threshold ---")
print(f"  Threshold: {best_threshold:.4f}")
print(f"  F1: {best_f1:.4f}")
print(f"  Precision: {precision[best_idx]:.4f}")
print(f"  Recall: {recall[best_idx]:.4f}")

# --- Cost-Sensitive Threshold ---
# FN maliyeti > FP maliyeti (10:1 oranı)
# Cost = 10*FN + 1*FP → minimize et
print(f"\n--- Cost-Sensitive Threshold (FN:FP = 10:1) ---")
costs = []
for thr in np.arange(0.01, 0.50, 0.01):
    y_pred = (test_pred >= thr).astype(int)
    fn = int(((y_pred == 0) & (y_test == 1)).sum())
    fp = int(((y_pred == 1) & (y_test == 0)).sum())
    cost = 10 * fn + 1 * fp
    costs.append((thr, cost, fn, fp))

costs_df = pd.DataFrame(costs, columns=['threshold', 'cost', 'fn', 'fp'])
best_cost_row = costs_df.loc[costs_df['cost'].idxmin()]
print(f"  Optimal threshold: {best_cost_row['threshold']:.2f}")
print(f"  Cost: {int(best_cost_row['cost'])}")
print(f"  FN: {int(best_cost_row['fn'])} FP: {int(best_cost_row['fp'])}")

# Cost-sensitive threshold ile metrikler
y_pred_cost = (test_pred >= best_cost_row['threshold']).astype(int)
print(f"  Precision: {precision_score(y_test, y_pred_cost, zero_division=0):.4f}")
print(f"  Recall: {recall_score(y_test, y_pred_cost, zero_division=0):.4f}")
print(f"  F1: {f1_score(y_test, y_pred_cost):.4f}")

# --- Tüm threshold'ları göster ---
print(f"\n--- Threshold Detay Tablosu ---")
print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'FN':>6} {'FP':>8} {'Cost':>8}")
print("-" * 65)
for thr in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, best_threshold, 0.30, 0.40, 0.50]:
    y_pred = (test_pred >= thr).astype(int)
    fn = int(((y_pred == 0) & (y_test == 1)).sum())
    fp = int(((y_pred == 1) & (y_test == 0)).sum())
    cost = 10 * fn + fp
    p = precision_score(y_test, y_pred, zero_division=0)
    r = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred)
    print(f"{thr:>10.4f} {p:>10.4f} {r:>8.4f} {f1:>8.4f} {fn:>6} {fp:>8} {cost:>8}")

# --- Grafikler ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Precision-Recall curve
axes[0].plot(recall, precision, 'b-', linewidth=2)
axes[0].axvline(x=recall[best_idx], color='r', linestyle='--', label=f'Best F1={best_f1:.4f}')
axes[0].set_xlabel('Recall')
axes[0].set_ylabel('Precision')
axes[0].set_title('Precision-Recall Curve')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Cost vs Threshold
axes[1].plot(costs_df['threshold'], costs_df['cost'], 'b-', linewidth=2)
axes[1].axvline(x=best_cost_row['threshold'], color='r', linestyle='--', label=f'Best thr={best_cost_row["threshold"]:.2f}')
axes[1].set_xlabel('Threshold')
axes[1].set_ylabel('Cost (10*FN + 1*FP)')
axes[1].set_title('Cost-Sensitive Threshold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "threshold_optimization.png", dpi=150)
plt.close()
print(f"\n  threshold_optimization.png kaydedildi")

# --- Kaydet ---
with open(OUTPUT_DIR / "optimal_thresholds.pkl", 'wb') as f:
    pickle.dump({
        'f1_optimal': best_threshold,
        'cost_optimal': float(best_cost_row['threshold']),
        'f1_score': best_f1,
    }, f)

print("\n✅ Threshold optimizasyonu tamamlandı!")

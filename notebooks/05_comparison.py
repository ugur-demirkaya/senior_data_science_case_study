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
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

print("=" * 60)
print("  HÜCRE 5: UNSUPERVISED vs SUPERVIZED KARŞILAŞTIRMA")
print("=" * 60)

# --- Veri Yükle ---
y_test = pd.read_parquet(OUTPUT_DIR / "y_test.parquet")['isFraud'].values
X_test_full = pd.read_parquet(DATA_DIR / "processed" / "featured_data.parquet")

# Time-based split ile test index'lerini bul
cutoff = X_test_full['TransactionDT'].quantile(0.8)
test_mask = X_test_full['TransactionDT'] > cutoff
test_df = X_test_full[test_mask].reset_index(drop=True)
y_full = test_df['isFraud'].values

# Unsupervised skorlar
anomaly_scores = pd.read_parquet(DATA_DIR / "outputs" / "anomaly_scores.parquet")
context_scores = pd.read_parquet(DATA_DIR / "outputs" / "context_adjusted_scores.parquet")
rule_scores = pd.read_parquet(DATA_DIR / "outputs" / "rule_evaluation.parquet")

# Test kısmına karşılık gelen skorlar
anomaly_test = anomaly_scores.iloc[test_mask.values].reset_index(drop=True)
context_test = context_scores.iloc[test_mask.values].reset_index(drop=True)
rule_test = rule_scores.iloc[test_mask.values].reset_index(drop=True)

# Supervized skor
best_model = joblib.load(OUTPUT_DIR / "best_model.pkl")
X_test_model = pd.read_parquet(OUTPUT_DIR / "X_test.parquet")
supervized_pred = best_model.predict_proba(X_test_model)[:, 1]

print(f"Test set: {len(y_full)} rows, fraud: {y_full.mean()*100:.2f}%")
print(f"Supervized model: {type(best_model).__name__}")

# --- AUC Karşılaştırma ---
print("\n" + "=" * 60)
print("  AUC-ROC KARŞILAŞTIRMA")
print("=" * 60)

scores = {
    'Anomaly (raw)': anomaly_test['anomaly_score'].values,
    'Adjusted (context)': context_test['anomaly_score_adjusted'].values,
    'Final (rules)': rule_test['anomaly_score_final'].values,
    'Supervized': supervized_pred,
}

results = {}
for name, pred in scores.items():
    if len(pred) != len(y_full):
        print(f"  UYARI: {name} uzunluk uyumsuzluğu ({len(pred)} vs {len(y_full)}), kırpılıyor")
        pred = pred[:len(y_full)]
    auc = roc_auc_score(y_full, pred)
    ap = average_precision_score(y_full, pred)
    fraud_mean = pred[y_full == 1].mean()
    norm_mean = pred[y_full == 0].mean()
    sep = fraud_mean - norm_mean
    results[name] = {'auc': auc, 'ap': ap, 'fraud_mean': fraud_mean, 'norm_mean': norm_mean, 'separation': sep}
    print(f"  {name:<25} AUC={auc:.4f} AP={ap:.4f} Sep={sep:+.4f} (F={fraud_mean:.4f} N={norm_mean:.4f})")

# --- Separation Karşılaştırma ---
print("\n" + "=" * 60)
print("  SEPARATION KARŞILAŞTIRMA")
print("=" * 60)
print(f"  {'Model':<25} {'Fraud Mean':>11} {'Normal Mean':>12} {'Separation':>11}")
print("-" * 62)
for name, r in sorted(results.items(), key=lambda x: -x[1]['separation']):
    print(f"  {name:<25} {r['fraud_mean']:>11.4f} {r['norm_mean']:>12.4f} {r['separation']:>+11.4f}")

# --- ROC Curve ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

colors = {'Anomaly (raw)': 'blue', 'Adjusted (context)': 'orange', 'Final (rules)': 'green', 'Supervized': 'red'}
for name, pred in scores.items():
    if len(pred) != len(y_full):
        pred = pred[:len(y_full)]
    fpr, tpr, _ = roc_curve(y_full, pred)
    auc = results[name]['auc']
    axes[0].plot(fpr, tpr, color=colors[name], label=f'{name} (AUC={auc:.4f})', linewidth=2)

axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3)
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curve: Unsupervised vs Supervized')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Score distributions
for name in ['Final (rules)', 'Supervized']:
    pred = scores[name]
    if len(pred) != len(y_full):
        pred = pred[:len(y_full)]
    axes[1].hist(pred[y_full == 0], bins=50, alpha=0.5, label=f'{name} Normal', density=True)
    axes[1].hist(pred[y_full == 1], bins=50, alpha=0.5, label=f'{name} Fraud', density=True)

axes[1].set_xlabel('Score')
axes[1].set_ylabel('Density')
axes[1].set_title('Score Distributions: Final (rules) vs Supervized')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "unsupervised_vs_supervized.png", dpi=150)
plt.close()
print(f"\n  unsupervised_vs_supervized.png kaydedildi")

# --- Kaydet ---
with open(OUTPUT_DIR / "comparison_results.pkl", 'wb') as f:
    pickle.dump(results, f)

# Test için transaction ID'leri kaydet (ensemble için)
test_txn_ids = test_df['TransactionID'].values
np.save(OUTPUT_DIR / "test_txn_ids.npy", test_txn_ids)
np.save(OUTPUT_DIR / "y_test_full.npy", y_full)
np.save(OUTPUT_DIR / "final_scores_test.npy", scores['Final (rules)'])
np.save(OUTPUT_DIR / "supervized_scores_test.npy", scores['Supervized'])

print("\n✅ Karşılaştırma tamamlandı!")

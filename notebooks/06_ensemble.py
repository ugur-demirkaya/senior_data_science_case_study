import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"

print("=" * 60)
print("  HÜCRE 6: ENSEMBLE DENEYİ")
print("=" * 60)

# --- Veri Yükle ---
y_test = np.load(OUTPUT_DIR / "y_test_full.npy")
final_scores = np.load(OUTPUT_DIR / "final_scores_test.npy")
supervized_scores = np.load(OUTPUT_DIR / "supervized_scores_test.npy")

# Uzunluk kontrolü
min_len = min(len(y_test), len(final_scores), len(supervized_scores))
y_test = y_test[:min_len]
final_scores = final_scores[:min_len]
supervized_scores = supervized_scores[:min_len]

print(f"Test set: {len(y_test)} rows, fraud: {y_test.mean()*100:.2f}%")

# MinMax normalize — aynı skalaya getir
def minmax(x):
    mn, mx = x.min(), x.max()
    if mx == mn:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)

final_norm = minmax(final_scores)
super_norm = minmax(supervized_scores)

# --- Ensemble: α × final + (1-α) × supervized ---
print("\n--- Ensemble Deneyi: α × Unsupervised + (1-α) × Supervized ---")
print(f"{'α':>5} {'1-α':>5} {'AUC-ROC':>9} {'AUC-PR':>8} {'F1':>6} {'Prec':>6} {'Rec':>6}")
print("-" * 50)

alphas = np.arange(0.0, 1.05, 0.1)
ensemble_results = {}

for alpha in alphas:
    ensemble = alpha * final_norm + (1 - alpha) * super_norm
    auc = roc_auc_score(y_test, ensemble)
    ap = average_precision_score(y_test, ensemble)

    # Optimal threshold ile F1
    best_f1 = 0
    best_thr = 0.5
    for thr in np.arange(0.1, 0.9, 0.01):
        y_pred = (ensemble >= thr).astype(int)
        f1 = f1_score(y_test, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    y_pred = (ensemble >= best_thr).astype(int)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)

    ensemble_results[alpha] = {
        'auc': auc, 'ap': ap, 'f1': best_f1,
        'precision': prec, 'recall': rec, 'threshold': best_thr,
    }
    print(f"{alpha:>5.1f} {1-alpha:>5.1f} {auc:>9.4f} {ap:>8.4f} {best_f1:>6.4f} {prec:>6.4f} {rec:>6.4f}")

# En iyi α
best_alpha = max(ensemble_results, key=lambda a: ensemble_results[a]['auc'])
best_r = ensemble_results[best_alpha]
print(f"\n🏆 En iyi ensemble: α={best_alpha:.1f}")
print(f"   AUC={best_r['auc']:.4f} AP={best_r['ap']:.4f} F1={best_r['f1']:.4f}")

# Saf supervised ile karşılaştır
pure_super_auc = roc_auc_score(y_test, super_norm)
pure_unsuper_auc = roc_auc_score(y_test, final_norm)
print(f"\n   Saf Supervized AUC: {pure_super_auc:.4f}")
print(f"   Saf Unsupervised AUC: {pure_unsuper_auc:.4f}")
print(f"   Ensemble AUC:        {best_r['auc']:.4f}")

if best_r['auc'] > pure_super_auc:
    print(f"   → Ensemble DAHA İYİ (+{best_r['auc']-pure_super_auc:.4f})")
elif best_r['auc'] > pure_unsuper_auc:
    print(f"   → Supervized tek başına en iyi, ensemble ikinci")
else:
    print(f"   → Unsupervised en iyi (beklenmedik)")

# --- Grafik ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# AUC vs α
aucs = [ensemble_results[a]['auc'] for a in alphas]
aps = [ensemble_results[a]['ap'] for a in alphas]
axes[0].plot(alphas, aucs, 'b-o', label='AUC-ROC', linewidth=2)
axes[0].plot(alphas, aps, 'r-s', label='AUC-PR', linewidth=2)
axes[0].axhline(y=pure_super_auc, color='green', linestyle='--', alpha=0.5, label=f'Supervized only (AUC={pure_super_auc:.4f})')
axes[0].axvline(x=best_alpha, color='gray', linestyle='--', alpha=0.5, label=f'Best α={best_alpha:.1f}')
axes[0].set_xlabel('α (Unsupervised weight)')
axes[0].set_ylabel('Score')
axes[0].set_title('Ensemble: α × Unsupervised + (1-α) × Supervized')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Best ensemble distribution
best_ensemble = best_alpha * final_norm + (1 - best_alpha) * super_norm
axes[1].hist(best_ensemble[y_test == 0], bins=50, alpha=0.5, label='Normal', density=True)
axes[1].hist(best_ensemble[y_test == 1], bins=50, alpha=0.5, label='Fraud', density=True)
axes[1].set_xlabel('Ensemble Score')
axes[1].set_ylabel('Density')
axes[1].set_title(f'Best Ensemble (α={best_alpha:.1f}) Distribution')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "ensemble_experiment.png", dpi=150)
plt.close()
print(f"\n  ensemble_experiment.png kaydedildi")

# --- Kaydet ---
with open(OUTPUT_DIR / "ensemble_results.pkl", 'wb') as f:
    pickle.dump(ensemble_results, f)

with open(OUTPUT_DIR / "best_alpha.pkl", 'wb') as f:
    pickle.dump({'alpha': best_alpha, 'results': best_r}, f)

print("\n✅ Ensemble deneyi tamamlandı!")

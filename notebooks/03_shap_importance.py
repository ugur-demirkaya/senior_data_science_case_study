import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import pickle
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from loguru import logger

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"

print("=" * 60)
print("  HÜCRE 3: SHAP FEATURE IMPORTANCE")
print("=" * 60)

# --- Veri Yükle ---
X_test = pd.read_parquet(OUTPUT_DIR / "X_test.parquet")
y_test = pd.read_parquet(OUTPUT_DIR / "y_test.parquet")['isFraud'].values

best_model = joblib.load(OUTPUT_DIR / "best_model.pkl")
print(f"Model tipi: {type(best_model).__name__}")

# --- SHAP hesaplama ---
print("\nSHAP değerleri hesaplanıyor (bu birkaç dakika sürebilir)...")

# TreeExplainer — hızlı
explainer = shap.TreeExplainer(best_model)

# Test setinden sample al (tamamı çok yavaş olabilir)
n_sample = min(10000, len(X_test))
np.random.seed(42)
sample_idx = np.random.choice(len(X_test), n_sample, replace=False)
X_sample = X_test.iloc[sample_idx]

shap_values = explainer.shap_values(X_sample)
print(f"SHAP hesaplandı: {type(shap_values)}")

# --- Top-20 Feature Importance ---
print("\n--- TOP-20 FEATURE IMPORTANCE ---")

if isinstance(shap_values, list):
    sv = shap_values[1]  # class 1 (fraud)
else:
    sv = shap_values

mean_abs_shap = np.abs(sv).mean(axis=0)
feature_names = X_sample.columns.tolist()

importance_df = pd.DataFrame({
    'feature': feature_names,
    'mean_abs_shap': mean_abs_shap,
}).sort_values('mean_abs_shap', ascending=False)

print("\nTop-20:")
for i, row in importance_df.head(20).iterrows():
    print(f"  {row['feature']:<35} SHAP={row['mean_abs_shap']:.4f}")

# Low importance features
low_thresh = importance_df['mean_abs_shap'].quantile(0.25)
low_features = importance_df[importance_df['mean_abs_shap'] < low_thresh]['feature'].tolist()
print(f"\nLow importance (<Q1, SHAP<{low_thresh:.5f}): {len(low_features)} feature")

# --- Görselleştirme ---
print("\nGrafikler kaydediliyor...")

fig, ax = plt.subplots(figsize=(10, 8))
top20 = importance_df.head(20).sort_values('mean_abs_shap')
ax.barh(top20['feature'], top20['mean_abs_shap'], color='steelblue')
ax.set_xlabel('Mean |SHAP value|')
ax.set_title('Top-20 Feature Importance (SHAP)')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_top20.png", dpi=150)
plt.close()
print(f"  shap_top20.png kaydedildi")

# SHAP summary plot
fig, ax = plt.subplots(figsize=(10, 8))
if isinstance(shap_values, list):
    shap.summary_plot(shap_values[1], X_sample, max_display=20, show=False)
else:
    shap.summary_plot(shap_values, X_sample, max_display=20, show=False)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_summary.png", dpi=150)
plt.close()
print(f"  shap_summary.png kaydedildi")

# --- Kaydet ---
importance_df.to_csv(OUTPUT_DIR / "shap_importance.csv", index=False)
with open(OUTPUT_DIR / "low_importance_features.pkl", 'wb') as f:
    pickle.dump(low_features, f)

print("\n✅ SHAP analizi tamamlandı!")

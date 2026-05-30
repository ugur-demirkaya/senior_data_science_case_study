import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import pickle
from loguru import logger

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("  HÜCRE 1: VERİ HAZIRLAMA")
print("=" * 60)

# --- 1. Veri Yükleme ---
print("\n[1/6] Featured data yükleniyor...")
df = pd.read_parquet(Path(__file__).resolve().parent.parent / "data" / "processed" / "featured_data.parquet")
print(f"  Shape: {df.shape}")
print(f"  Fraud oranı: {df['isFraud'].mean()*100:.2f}%")

# --- 2. Time-based Split ---
print("\n[2/6] Time-based split (80/20)...")
cutoff = df['TransactionDT'].quantile(0.8)
train = df[df['TransactionDT'] <= cutoff].copy()
test = df[df['TransactionDT'] > cutoff].copy()
print(f"  Train: {len(train)} (fraud: {train['isFraud'].mean()*100:.2f}%)")
print(f"  Test:  {len(test)} (fraud: {test['isFraud'].mean()*100:.2f}%)")

# --- 3. Hedef ve ID kolonlarını ayır ---
drop_cols = ['TransactionID', 'TransactionDT', 'isFraud']
y_train = train['isFraud'].values
y_test = test['isFraud'].values
X_train = train.drop(columns=[c for c in drop_cols if c in train.columns])
X_test = test.drop(columns=[c for c in drop_cols if c in test.columns])

# --- 4. Null Handling ---
print("\n[3/6] Null handling...")
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X_train.select_dtypes(include=['object', 'string']).columns.tolist()

# >95% null kolonları düşür
high_null = [c for c in num_cols if X_train[c].isnull().mean() > 0.95]
print(f"  >95% null düşürülen numeric kolon: {len(high_null)}")
X_train = X_train.drop(columns=high_null)
X_test = X_test.drop(columns=high_null)
num_cols = [c for c in num_cols if c not in high_null]

# Numeric: median imputation
print(f"  Median imputation: {len(num_cols)} numeric kolon")
medians = X_train[num_cols].median()
X_train[num_cols] = X_train[num_cols].fillna(medians)
X_test[num_cols] = X_test[num_cols].fillna(medians)

# Categorical: "missing" imputation
print(f"  'missing' imputation: {len(cat_cols)} categorical kolon")
X_train[cat_cols] = X_train[cat_cols].fillna("missing")
X_test[cat_cols] = X_test[cat_cols].fillna("missing")

# --- 5. Feature Engineering ---
print("\n[4/6] Ek feature engineering...")

# log1p(TransactionAmt)
if 'TransactionAmt' in X_train.columns:
    X_train['TransactionAmt_log'] = np.log1p(X_train['TransactionAmt'])
    X_test['TransactionAmt_log'] = np.log1p(X_test['TransactionAmt'])
    print("  TransactionAmt_log eklendi")

# --- 6. Frequency Encoding ---
print("\n[5/6] Frequency encoding...")
freq_encode_cols = []
for col in cat_cols:
    nunique = X_train[col].nunique()
    if nunique > 3:
        freq_encode_cols.append(col)

print(f"  Frequency encoding uygulanacak: {len(freq_encode_cols)} kolon")
for col in freq_encode_cols:
    freq_map = X_train[col].value_counts(normalize=True).to_dict()
    X_train[f"{col}_freq"] = X_train[col].map(freq_map).fillna(0)
    X_test[f"{col}_freq"] = X_test[col].map(freq_map).fillna(0)

# CatBoost için categorical kolonları bırak, LightGBM/XGBoost için one-hot değil frequency yeterli
X_train_model = X_train.drop(columns=cat_cols)
X_test_model = X_test.drop(columns=cat_cols)

# Sonsuz değerleri temizle
X_train_model = X_train_model.replace([np.inf, -np.inf], np.nan).fillna(0)
X_test_model = X_test_model.replace([np.inf, -np.inf], np.nan).fillna(0)

print(f"\n[6/6] Sonuç:")
print(f"  X_train: {X_train_model.shape}")
print(f"  X_test:  {X_test_model.shape}")
print(f"  Feature sayısı: {X_train_model.shape[1]}")
print(f"  Null kalan: {X_train_model.isnull().sum().sum()}")

# --- Kaydet ---
print("\nKaydediliyor...")
X_train_model.to_parquet(OUTPUT_DIR / "X_train.parquet", index=False)
X_test_model.to_parquet(OUTPUT_DIR / "X_test.parquet", index=False)
pd.Series(y_train, name='isFraud').to_frame().to_parquet(OUTPUT_DIR / "y_train.parquet", index=False)
pd.Series(y_test, name='isFraud').to_frame().to_parquet(OUTPUT_DIR / "y_test.parquet", index=False)

# CatBoost için categorical index'li versiyon
cat_idx = [X_train_model.columns.tolist().index(f"{c}_freq") for c in freq_encode_cols if f"{c}_freq" in X_train_model.columns]
with open(OUTPUT_DIR / "cat_features_idx.pkl", 'wb') as f:
    pickle.dump(cat_idx, f)

print("\n✅ Veri hazırlama tamamlandı!")
print(f"  Dosyalar: {OUTPUT_DIR}")

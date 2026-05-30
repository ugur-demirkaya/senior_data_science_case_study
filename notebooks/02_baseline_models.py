import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import pickle
import time
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from loguru import logger

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"

print("=" * 60)
print("  HÜCRE 2: BASELINE — LightGBM / XGBoost / CatBoost")
print("=" * 60)

# --- Veri Yükle ---
print("\nVeri yükleniyor...")
X_train = pd.read_parquet(OUTPUT_DIR / "X_train.parquet")
X_test = pd.read_parquet(OUTPUT_DIR / "X_test.parquet")
y_train = pd.read_parquet(OUTPUT_DIR / "y_train.parquet")['isFraud'].values
y_test = pd.read_parquet(OUTPUT_DIR / "y_test.parquet")['isFraud'].values

scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Scale pos weight: {scale_pos:.1f}")

results = {}

# ============================================
# 1. LightGBM
# ============================================
print("\n" + "=" * 40)
print("  LightGBM — 5-Fold CV + Test")
print("=" * 40)

lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'max_depth': 7,
    'num_leaves': 64,
    'min_child_samples': 50,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'scale_pos_weight': scale_pos,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'verbose': -1,
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_aucs = []
cv_aps = []

t0 = time.time()
for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
    X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
    y_tr, y_va = y_train[tr_idx], y_train[va_idx]

    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])

    va_pred = model.predict_proba(X_va)[:, 1]
    cv_aucs.append(roc_auc_score(y_va, va_pred))
    cv_aps.append(average_precision_score(y_va, va_pred))
    print(f"  Fold {fold+1}: AUC={cv_aucs[-1]:.4f} AP={cv_aps[-1]:.4f}")

lgb_cv_time = time.time() - t0
print(f"  CV Ortalama: AUC={np.mean(cv_aucs):.4f}±{np.std(cv_aucs):.4f} AP={np.mean(cv_aps):.4f}")

# Final model — tüm train ile
lgb_model = lgb.LGBMClassifier(**lgb_params)
lgb_model.fit(X_train, y_train)
lgb_test_pred = lgb_model.predict_proba(X_test)[:, 1]
lgb_test_auc = roc_auc_score(y_test, lgb_test_pred)
lgb_test_ap = average_precision_score(y_test, lgb_test_pred)

for thr in [0.5, 0.3, 0.2, 0.1, 0.05]:
    y_pred = (lgb_test_pred >= thr).astype(int)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    print(f"  Test thr={thr}: AUC={lgb_test_auc:.4f} AP={lgb_test_ap:.4f} P={prec:.3f} R={rec:.3f} F1={f1:.3f}")

results['LightGBM'] = {
    'cv_auc': np.mean(cv_aucs), 'cv_ap': np.mean(cv_aps),
    'test_auc': lgb_test_auc, 'test_ap': lgb_test_ap,
    'test_pred': lgb_test_pred, 'time': lgb_cv_time,
}

# ============================================
# 2. XGBoost
# ============================================
print("\n" + "=" * 40)
print("  XGBoost — 5-Fold CV + Test")
print("=" * 40)

xgb_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'max_depth': 7,
    'min_child_weight': 50,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'scale_pos_weight': scale_pos,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': 42,
    'verbosity': 0,
    'early_stopping_rounds': 50,
}

cv_aucs = []
cv_aps = []

t0 = time.time()
for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
    X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
    y_tr, y_va = y_train[tr_idx], y_train[va_idx]

    model = xgb.XGBClassifier(**xgb_params)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    va_pred = model.predict_proba(X_va)[:, 1]
    cv_aucs.append(roc_auc_score(y_va, va_pred))
    cv_aps.append(average_precision_score(y_va, va_pred))
    print(f"  Fold {fold+1}: AUC={cv_aucs[-1]:.4f} AP={cv_aps[-1]:.4f}")

xgb_cv_time = time.time() - t0
print(f"  CV Ortalama: AUC={np.mean(cv_aucs):.4f}±{np.std(cv_aucs):.4f} AP={np.mean(cv_aps):.4f}")

xgb_model = xgb.XGBClassifier(**xgb_params)
xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
xgb_test_pred = xgb_model.predict_proba(X_test)[:, 1]
xgb_test_auc = roc_auc_score(y_test, xgb_test_pred)
xgb_test_ap = average_precision_score(y_test, xgb_test_pred)

for thr in [0.5, 0.3, 0.2, 0.1, 0.05]:
    y_pred = (xgb_test_pred >= thr).astype(int)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    print(f"  Test thr={thr}: AUC={xgb_test_auc:.4f} AP={xgb_test_ap:.4f} P={prec:.3f} R={rec:.3f} F1={f1:.3f}")

results['XGBoost'] = {
    'cv_auc': np.mean(cv_aucs), 'cv_ap': np.mean(cv_aps),
    'test_auc': xgb_test_auc, 'test_ap': xgb_test_ap,
    'test_pred': xgb_test_pred, 'time': xgb_cv_time,
}

# ============================================
# KARŞILAŞTIRMA TABLOSU
# ============================================
print("\n" + "=" * 60)
print("  KARŞILAŞTIRMA TABLOSU")
print("=" * 60)
print(f"{'Model':<12} {'CV AUC':>8} {'Test AUC':>9} {'Test AP':>8} {'Süre(s)':>8}")
print("-" * 50)
for name, r in results.items():
    print(f"{name:<12} {r['cv_auc']:>8.4f} {r['test_auc']:>9.4f} {r['test_ap']:>8.4f} {r['time']:>8.1f}")

# En iyi model
best_name = max(results, key=lambda k: results[k]['test_auc'])
print(f"\n🏆 En iyi model: {best_name} (AUC={results[best_name]['test_auc']:.4f})")

# Kaydet
for name, r in results.items():
    np.save(OUTPUT_DIR / f"{name.lower()}_test_pred.npy", r['test_pred'])

with open(OUTPUT_DIR / "baseline_results.pkl", 'wb') as f:
    pickle.dump({k: {kk: vv for kk, vv in v.items() if kk != 'test_pred'} for k, v in results.items()}, f)

# En iyi modeli kaydet
import joblib
if best_name == 'LightGBM':
    joblib.dump(lgb_model, OUTPUT_DIR / "best_model.pkl")
elif best_name == 'XGBoost':
    joblib.dump(xgb_model, OUTPUT_DIR / "best_model.pkl")
else:
    joblib.dump(cb_model, OUTPUT_DIR / "best_model.pkl")

print(f"\n✅ Model kaydedildi: {OUTPUT_DIR / 'best_model.pkl'}")

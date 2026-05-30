import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import RobustScaler

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

print("=" * 60)
print("  HUCRE 9: UNSUPERVISED ALGORITMA DENEYLERI")
print("=" * 60)

# --- Veri Yükle ---
print("\nVeri yukleniyor...")
featured = pd.read_parquet(DATA_DIR / "processed" / "featured_data.parquet")
anomaly = pd.read_parquet(DATA_DIR / "outputs" / "anomaly_scores.parquet")

y_full = featured["isFraud"].values

# Time-based split
cutoff = featured["TransactionDT"].quantile(0.8)
test_mask = featured["TransactionDT"] > cutoff
train_mask = ~test_mask

y_test = featured.loc[test_mask, "isFraud"].values

print(f"Full: {len(y_full)}, Test: {len(y_test)}, Fraud: {y_test.mean()*100:.2f}%")

# ============================================
# Feature Setleri Hazirla
# ============================================
print("\nFeature setleri hazirlaniyor...")

drop_cols = ["TransactionID", "TransactionDT", "isFraud"]

# SET A: ColumnDetector feature'lari (top-30 varyans)
num_cols = featured.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in num_cols if c not in drop_cols]
variances = featured.loc[train_mask, num_cols].var().sort_values(ascending=False)
top30_cols = variances.head(30).index.tolist()

# SET B: MultivariateDetector feature'lari (50 feature)
domain_features = [
    "txn_hour", "day_of_week", "is_weekend", "is_night", "is_business_hours",
    "time_since_last_txn", "txn_count_prior", "night_high_amount", "weekend_high_amount",
    "user_expanding_mean", "user_expanding_std", "amount_zscore",
    "amount_ratio_to_mean", "user_amount_cv", "is_trusted_user",
    "card_addr_freq", "card_n_addr", "email_domain_match", "user_n_device_types",
    "c_cols_sum", "c_cols_mean", "c_cols_std", "d_cols_null_count", "d_cols_mean",
    "geo_risk_score", "is_foreign", "product_rarity", "is_high_volume_user",
    "m_cols_match_count", "TransactionAmt",
]
domain_features = [f for f in domain_features if f in featured.columns]

remaining_n = 50 - len(domain_features)
if remaining_n > 0:
    remaining_cols = [c for c in variances.index if c not in domain_features and c not in drop_cols]
    domain_features.extend(remaining_cols[:remaining_n])

mv_cols = [c for c in domain_features if c in featured.columns][:50]

# SET C: Multivariate + Frequency Encoding
cat_cols = featured.select_dtypes(include=["object", "string"]).columns.tolist()
freq_encode_cols = [c for c in cat_cols if featured[c].nunique() > 3]

train_df = featured.loc[train_mask].copy()
test_df = featured.loc[test_mask].copy()

freq_maps = {}
for col in freq_encode_cols:
    freq_maps[col] = train_df[col].value_counts(normalize=True).to_dict()

for col in freq_encode_cols:
    train_df[f"{col}_freq"] = train_df[col].map(freq_maps[col]).fillna(0)
    test_df[f"{col}_freq"] = test_df[col].map(freq_maps[col]).fillna(0)

mv_freq_cols = mv_cols + [f"{c}_freq" for c in freq_encode_cols]
mv_freq_cols = [c for c in mv_freq_cols if c in train_df.columns]

print(f"SET A (Column): {len(top30_cols)} feature")
print(f"SET B (Multivariate): {len(mv_cols)} feature")
print(f"SET C (Multivariate+Freq): {len(mv_freq_cols)} feature")

# --- Veri Hazirla ---
def prepare_data(df, cols, fillna=True):
    X = df[cols].copy()
    if fillna:
        for c in X.select_dtypes(include=[np.number]).columns:
            X[c] = X[c].fillna(X[c].median())
        for c in X.select_dtypes(include=["object", "string"]).columns:
            X[c] = X[c].fillna("missing")
    X = X.select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    return X

X_col_train = prepare_data(train_df, top30_cols)
X_col_test = prepare_data(test_df, top30_cols)

X_mv_train = prepare_data(train_df, mv_cols)
X_mv_test = prepare_data(test_df, mv_cols)

X_freq_train = prepare_data(train_df, mv_freq_cols)
X_freq_test = prepare_data(test_df, mv_freq_cols)

# Scale
scaler_col = RobustScaler()
X_col_train_s = scaler_col.fit_transform(X_col_train)
X_col_test_s = scaler_col.transform(X_col_test)

scaler_mv = RobustScaler()
X_mv_train_s = scaler_mv.fit_transform(X_mv_train)
X_mv_test_s = scaler_mv.transform(X_mv_test)

scaler_freq = RobustScaler()
X_freq_train_s = scaler_freq.fit_transform(X_freq_train)
X_freq_test_s = scaler_freq.transform(X_freq_test)

# ============================================
# Algoritmalari Tanimla
# ============================================
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from pyod.models.copod import COPOD
from pyod.models.ecod import ECOD
from pyod.models.hbos import HBOS
from pyod.models.knn import KNN

algorithms = {
    "IsolationForest": {
        "class": IsolationForest,
        "kwargs": {"contamination": 0.01, "random_state": 42, "n_jobs": -1},
        "needs_scale": True,
        "subsample": None,
        "score_method": "if_score",
    },
    "COPOD": {
        "class": COPOD,
        "kwargs": {"contamination": 0.01},
        "needs_scale": False,
        "subsample": None,
        "score_method": "pyod_score",
    },
    "ECOD": {
        "class": ECOD,
        "kwargs": {"contamination": 0.01},
        "needs_scale": False,
        "subsample": None,
        "score_method": "pyod_score",
    },
    "HBOS": {
        "class": HBOS,
        "kwargs": {"contamination": 0.01, "n_bins": "auto"},
        "needs_scale": False,
        "subsample": None,
        "score_method": "pyod_score",
    },
    "LOF": {
        "class": LocalOutlierFactor,
        "kwargs": {"contamination": 0.01, "n_jobs": -1},
        "needs_scale": True,
        "subsample": 50000,
        "score_method": "lof_score",
    },
    "KNN": {
        "class": KNN,
        "kwargs": {"contamination": 0.01, "n_jobs": -1},
        "needs_scale": True,
        "subsample": 50000,
        "score_method": "pyod_score",
    },
}

# ============================================
# DENEY A: ColumnDetector (30 kolon)
# ============================================
print("\n" + "=" * 60)
print("  DENEY A: ColumnDetector (30 numeric kolon)")
print("=" * 60)

results_col = []
for name, cfg in algorithms.items():
    print(f"\n  {name}...")
    try:
        if cfg["subsample"]:
            idx = np.random.choice(len(X_col_train_s), min(cfg["subsample"], len(X_col_train_s)), replace=False)
            X_tr = X_col_train_s[idx]
        else:
            X_tr = X_col_train_s

        t0 = time.time()
        model = cfg["class"](**cfg["kwargs"])
        model.fit(X_tr)
        fit_time = time.time() - t0

        t0 = time.time()
        if cfg["score_method"] == "if_score":
            scores = -model.score_samples(X_col_test_s)
        elif cfg["score_method"] == "lof_score":
            scores = -model.fit_predict(X_col_test_s).astype(float)
            scores = np.where(scores == -1, 1.0, 0.0)
            scores = scores + np.random.uniform(0, 0.01, len(scores))
        elif cfg["score_method"] == "pyod_score":
            scores = model.decision_function(X_col_test_s)

        pred_time = time.time() - t0

        # MinMax normalize
        mn, mx = scores.min(), scores.max()
        if mx - mn > 1e-8:
            scores_norm = (scores - mn) / (mx - mn)
        else:
            scores_norm = np.zeros_like(scores)

        auc = roc_auc_score(y_test, scores_norm)
        ap = average_precision_score(y_test, scores_norm)

        print(f"    AP={ap:.4f}  AUC={auc:.4f}  fit={fit_time:.1f}s  pred={pred_time:.1f}s")
        results_col.append({
            "algorithm": name, "set": "column", "AP": ap, "AUC": auc,
            "fit_time": fit_time, "pred_time": pred_time,
        })
    except Exception as e:
        print(f"    HATA: {e}")
        results_col.append({
            "algorithm": name, "set": "column", "AP": np.nan, "AUC": np.nan,
            "fit_time": np.nan, "pred_time": np.nan,
        })

# ============================================
# DENEY B: MultivariateDetector (50 feature)
# ============================================
print("\n" + "=" * 60)
print("  DENEY B: MultivariateDetector (50 feature)")
print("=" * 60)

results_mv = []
for name, cfg in algorithms.items():
    print(f"\n  {name}...")
    try:
        if cfg["subsample"]:
            idx = np.random.choice(len(X_mv_train_s), min(cfg["subsample"], len(X_mv_train_s)), replace=False)
            X_tr = X_mv_train_s[idx]
        else:
            X_tr = X_mv_train_s

        t0 = time.time()
        model = cfg["class"](**cfg["kwargs"])
        model.fit(X_tr)
        fit_time = time.time() - t0

        t0 = time.time()
        if cfg["score_method"] == "if_score":
            scores = -model.score_samples(X_mv_test_s)
        elif cfg["score_method"] == "lof_score":
            scores = -model.fit_predict(X_mv_test_s).astype(float)
            scores = np.where(scores == -1, 1.0, 0.0)
            scores = scores + np.random.uniform(0, 0.01, len(scores))
        elif cfg["score_method"] == "pyod_score":
            scores = model.decision_function(X_mv_test_s)

        pred_time = time.time() - t0

        mn, mx = scores.min(), scores.max()
        if mx - mn > 1e-8:
            scores_norm = (scores - mn) / (mx - mn)
        else:
            scores_norm = np.zeros_like(scores)

        auc = roc_auc_score(y_test, scores_norm)
        ap = average_precision_score(y_test, scores_norm)

        print(f"    AP={ap:.4f}  AUC={auc:.4f}  fit={fit_time:.1f}s  pred={pred_time:.1f}s")
        results_mv.append({
            "algorithm": name, "set": "multivariate", "AP": ap, "AUC": auc,
            "fit_time": fit_time, "pred_time": pred_time,
        })
    except Exception as e:
        print(f"    HATA: {e}")
        results_mv.append({
            "algorithm": name, "set": "multivariate", "AP": np.nan, "AUC": np.nan,
            "fit_time": np.nan, "pred_time": np.nan,
        })

# ============================================
# DENEY C: Multivariate + Frequency Encoding
# ============================================
print("\n" + "=" * 60)
print("  DENEY C: Multivariate + Frequency Encoding")
print("=" * 60)

results_freq = []
for name, cfg in algorithms.items():
    print(f"\n  {name}...")
    try:
        if cfg["subsample"]:
            idx = np.random.choice(len(X_freq_train_s), min(cfg["subsample"], len(X_freq_train_s)), replace=False)
            X_tr = X_freq_train_s[idx]
        else:
            X_tr = X_freq_train_s

        t0 = time.time()
        model = cfg["class"](**cfg["kwargs"])
        model.fit(X_tr)
        fit_time = time.time() - t0

        t0 = time.time()
        if cfg["score_method"] == "if_score":
            scores = -model.score_samples(X_freq_test_s)
        elif cfg["score_method"] == "lof_score":
            scores = -model.fit_predict(X_freq_test_s).astype(float)
            scores = np.where(scores == -1, 1.0, 0.0)
            scores = scores + np.random.uniform(0, 0.01, len(scores))
        elif cfg["score_method"] == "pyod_score":
            scores = model.decision_function(X_freq_test_s)

        pred_time = time.time() - t0

        mn, mx = scores.min(), scores.max()
        if mx - mn > 1e-8:
            scores_norm = (scores - mn) / (mx - mn)
        else:
            scores_norm = np.zeros_like(scores)

        auc = roc_auc_score(y_test, scores_norm)
        ap = average_precision_score(y_test, scores_norm)

        print(f"    AP={ap:.4f}  AUC={auc:.4f}  fit={fit_time:.1f}s  pred={pred_time:.1f}s")
        results_freq.append({
            "algorithm": name, "set": "multivariate+freq", "AP": ap, "AUC": auc,
            "fit_time": fit_time, "pred_time": pred_time,
        })
    except Exception as e:
        print(f"    HATA: {e}")
        results_freq.append({
            "algorithm": name, "set": "multivariate+freq", "AP": np.nan, "AUC": np.nan,
            "fit_time": np.nan, "pred_time": np.nan,
        })

# ============================================
# DENEY D: En Iyi Algoritma ile 5 Katman Aggregate
# ============================================
print("\n" + "=" * 60)
print("  DENEY D: En iyi algoritma ile aggregate AP")
print("=" * 60)

all_results = results_col + results_mv + results_freq
results_df = pd.DataFrame(all_results)

# Mevcut baseline skorlari (full dataset)
print("\nMevcut baseline (IsolationForest, full dataset):")
for name, col in [("column", "anomaly_column"), ("multivariate", "anomaly_multivariate"),
                   ("entity", "anomaly_entity"), ("temporal", "anomaly_temporal"),
                   ("supervized", "anomaly_supervized")]:
    if col in anomaly.columns:
        full_auc = roc_auc_score(y_full, anomaly[col])
        full_ap = average_precision_score(y_full, anomaly[col])
        print(f"  {name:<14} Full: AP={full_ap:.4f} AUC={full_auc:.4f}")

# Test set per-katman AP
print("\nMevcut baseline (IsolationForest, TEST set):")
for name, col in [("column", "anomaly_column"), ("multivariate", "anomaly_multivariate"),
                   ("entity", "anomaly_entity"), ("temporal", "anomaly_temporal"),
                   ("supervized", "anomaly_supervized")]:
    if col in anomaly.columns:
        test_scores = anomaly.loc[test_mask.values, col].values
        if len(test_scores) == len(y_test):
            t_auc = roc_auc_score(y_test, test_scores)
            t_ap = average_precision_score(y_test, test_scores)
            print(f"  {name:<14} Test: AP={t_ap:.4f} AUC={t_auc:.4f}")

# En iyi multivariate algoritmasini bul (freq encoding dahil)
mv_freq_results = results_df[results_df["set"] == "multivariate+freq"].dropna()
if len(mv_freq_results) > 0:
    best_row = mv_freq_results.loc[mv_freq_results["AP"].idxmax()]
    print(f"\nEn iyi multivariate+freq algoritma: {best_row['algorithm']} (AP={best_row['AP']:.4f})")

# En iyi column algoritmasini bul
col_results = results_df[results_df["set"] == "column"].dropna()
if len(col_results) > 0:
    best_col_row = col_results.loc[col_results["AP"].idxmax()]
    print(f"En iyi column algoritma: {best_col_row['algorithm']} (AP={best_col_row['AP']:.4f})")

# ============================================
# SONUCLAR TABLOSU
# ============================================
print("\n" + "=" * 60)
print("  SONUCLAR OZETI")
print("=" * 60)

for set_name in ["column", "multivariate", "multivariate+freq"]:
    subset = results_df[results_df["set"] == set_name].dropna(subset=["AP"])
    if len(subset) == 0:
        continue
    subset = subset.sort_values("AP", ascending=False)
    print(f"\n--- {set_name.upper()} ---")
    print(f"  {'Algoritma':<20} {'AP':>8} {'AUC':>8} {'Fit':>8} {'Pred':>8}")
    print("  " + "-" * 55)
    for _, row in subset.iterrows():
        marker = " *** BEST" if row["AP"] == subset["AP"].max() else ""
        print(f"  {row['algorithm']:<20} {row['AP']:>8.4f} {row['AUC']:>8.4f} {row['fit_time']:>7.1f}s {row['pred_time']:>7.1f}s{marker}")

# Frequency encoding katkisi
print("\n--- FREQUENCY ENCODING KATKISI ---")
mv_only = results_df[results_df["set"] == "multivariate"].dropna(subset=["AP"])
mv_freq_only = results_df[results_df["set"] == "multivariate+freq"].dropna(subset=["AP"])
for _, row_mv in mv_only.iterrows():
    match = mv_freq_only[mv_freq_only["algorithm"] == row_mv["algorithm"]]
    if len(match) > 0:
        row_freq = match.iloc[0]
        diff = row_freq["AP"] - row_mv["AP"]
        print(f"  {row_mv['algorithm']:<20} MV={row_mv['AP']:.4f}  MV+Freq={row_freq['AP']:.4f}  Fark={diff:+.4f}")

# ============================================
# GRAFIKLER
# ============================================
print("\nGrafikler ciziliyor...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, (set_name, title) in enumerate([
    ("column", "Column Detector (30 numeric)"),
    ("multivariate", "Multivariate Detector (50 feature)"),
    ("multivariate+freq", "Multivariate + Freq Encoding"),
]):
    subset = results_df[results_df["set"] == set_name].dropna(subset=["AP"]).sort_values("AP", ascending=True)
    if len(subset) == 0:
        continue
    colors = ["steelblue" if a != subset.iloc[-1]["algorithm"] else "red" for a in subset["algorithm"]]
    axes[idx].barh(subset["algorithm"], subset["AP"], color=colors)
    axes[idx].set_xlabel("AP (Average Precision)")
    axes[idx].set_title(title)
    axes[idx].grid(True, alpha=0.3, axis="x")
    for i, (_, row) in enumerate(subset.iterrows()):
        axes[idx].text(row["AP"] + 0.002, i, f'{row["AP"]:.4f}', va="center", fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "unsupervised_comparison.png", dpi=150)
plt.close()
print(f"  unsupervised_comparison.png kaydedildi")

# Freq encoding katki grafigi
fig, ax = plt.subplots(figsize=(10, 6))
algos = list(set(mv_only["algorithm"].tolist()) & set(mv_freq_only["algorithm"].tolist()))
mv_aps = [mv_only[mv_only["algorithm"] == a]["AP"].values[0] for a in algos]
freq_aps = [mv_freq_only[mv_freq_only["algorithm"] == a]["AP"].values[0] for a in algos]

x = np.arange(len(algos))
width = 0.35
ax.bar(x - width/2, mv_aps, width, label="Multivariate", color="steelblue")
ax.bar(x + width/2, freq_aps, width, label="Multivariate+Freq", color="coral")
ax.set_xticks(x)
ax.set_xticklabels(algos, rotation=45, ha="right")
ax.set_ylabel("AP (Average Precision)")
ax.set_title("Frequency Encoding Katkisi")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "freq_encoding_effect.png", dpi=150)
plt.close()
print(f"  freq_encoding_effect.png kaydedildi")

# --- Kaydet ---
results_df.to_csv(OUTPUT_DIR / "unsupervised_comparison.csv", index=False)
print(f"\n  unsupervised_comparison.csv kaydedildi")

print("\n" + "=" * 60)
print("  UNSUPERVISED DENEYLERI TAMAMLANDI!")
print("=" * 60)

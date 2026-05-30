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
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from pyod.models.copod import COPOD
from pyod.models.ecod import ECOD
from pyod.models.hbos import HBOS

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

print("=" * 60)
print("  HUCRE 10: COLUMN DETECTOR IYILESTIRME DENEYLERI")
print("=" * 60)

# --- Veri Yükle ---
print("\nVeri yukleniyor...")
featured = pd.read_parquet(DATA_DIR / "processed" / "featured_data.parquet")
anomaly = pd.read_parquet(DATA_DIR / "outputs" / "anomaly_scores.parquet")

y_full = featured["isFraud"].values
cutoff = featured["TransactionDT"].quantile(0.8)
test_mask = featured["TransactionDT"] > cutoff
train_mask = ~test_mask
y_test = featured.loc[test_mask, "isFraud"].values

print(f"Full: {len(y_full)}, Test: {len(y_test)}, Fraud: {y_test.mean()*100:.2f}%")

# --- Mevcut baseline ---
print("\nMevcut baseline:")
for name, col in [("column", "anomaly_column"), ("multivariate", "anomaly_multivariate")]:
    if col in anomaly.columns:
        test_scores = anomaly.loc[test_mask.values, col].values
        if len(test_scores) == len(y_test):
            ap = average_precision_score(y_test, test_scores)
            auc = roc_auc_score(y_test, test_scores)
            print(f"  {name:<14} AP={ap:.4f} AUC={auc:.4f}")

# ============================================
# Feature Setleri Hazirla
# ============================================
print("\nFeature setleri hazirlaniyor...")

drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
num_cols = featured.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in num_cols if c not in drop_cols]

# SET 1: Mevcut - top-30 varyans (baseline)
variances = featured.loc[train_mask, num_cols].var().sort_values(ascending=False)
top30_var = variances.head(30).index.tolist()

# SET 2: Domain-driven (C, D, card, addr, dist + SHAP top V)
domain_cols = [
    "TransactionAmt", "C1", "C2", "C4", "C6", "C7", "C8", "C10", "C11", "C12", "C13", "C14",
    "D1", "D2", "D3", "D4", "D10", "D11", "D15",
    "card1", "card2", "card3", "card5",
    "addr1", "addr2",
    "dist1",
    "V258", "V70", "V45", "V87",
]
domain_cols = [c for c in domain_cols if c in num_cols]

# SET 3: Domain + Engineered
engineered_cols = [
    "amount_zscore", "amount_ratio_to_mean", "user_expanding_std", "user_expanding_mean",
    "card_addr_freq", "card_n_addr", "d_cols_null_count", "d_cols_mean",
    "c_cols_sum", "c_cols_mean", "txn_hour", "is_night",
]
domain_eng_cols = domain_cols + [c for c in engineered_cols if c in num_cols]

print(f"SET 1 (top-30 varyans): {len(top30_var)} feature")
print(f"SET 2 (domain-driven): {len(domain_cols)} feature")
print(f"SET 3 (domain+engineered): {len(domain_eng_cols)} feature")

# --- Veri Hazirla ---
def prepare_and_scale(train_df, test_df, cols):
    X_tr = train_df[cols].fillna(train_df[cols].median()).replace([np.inf, -np.inf], np.nan).fillna(0)
    X_te = test_df[cols].fillna(train_df[cols].median()).replace([np.inf, -np.inf], np.nan).fillna(0)
    scaler = RobustScaler()
    X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), columns=cols, index=X_tr.index)
    X_te_s = pd.DataFrame(scaler.transform(X_te), columns=cols, index=X_te.index)
    return X_tr_s.values, X_te_s.values

train_df = featured.loc[train_mask]
test_df = featured.loc[test_mask]

X1_tr, X1_te = prepare_and_scale(train_df, test_df, top30_var)
X2_tr, X2_te = prepare_and_scale(train_df, test_df, domain_cols)
X3_tr, X3_te = prepare_and_scale(train_df, test_df, domain_eng_cols)

# ============================================
# DENEY A: Farkli Feature Setleri ile IF
# ============================================
print("\n" + "=" * 60)
print("  DENEY A: Feature Seti Karsilastirmasi (IF, cont=0.01)")
print("=" * 60)

results_a = []
for set_name, X_tr, X_te in [
    ("top30_var", X1_tr, X1_te),
    ("domain", X2_tr, X2_te),
    ("domain+eng", X3_tr, X3_te),
]:
    t0 = time.time()
    model = IsolationForest(contamination=0.01, random_state=42, n_jobs=-1)
    model.fit(X_tr)
    scores = -model.score_samples(X_te)
    elapsed = time.time() - t0

    mn, mx = scores.min(), scores.max()
    scores_norm = (scores - mn) / (mx - mn) if mx - mn > 1e-8 else np.zeros_like(scores)

    ap = average_precision_score(y_test, scores_norm)
    auc = roc_auc_score(y_test, scores_norm)
    print(f"  {set_name:<15} AP={ap:.4f} AUC={auc:.4f} time={elapsed:.1f}s")
    results_a.append({"experiment": "A_feature_set", "config": set_name, "AP": ap, "AUC": auc, "time": elapsed})

# ============================================
# DENEY B: Contamination Sweep
# ============================================
print("\n" + "=" * 60)
print("  DENEY B: Contamination Sweep (domain+eng, IF)")
print("=" * 60)

results_b = []
for cont in [0.01, 0.035, 0.05, 0.10]:
    t0 = time.time()
    model = IsolationForest(contamination=cont, random_state=42, n_jobs=-1)
    model.fit(X3_tr)
    scores = -model.score_samples(X3_te)
    elapsed = time.time() - t0

    mn, mx = scores.min(), scores.max()
    scores_norm = (scores - mn) / (mx - mn) if mx - mn > 1e-8 else np.zeros_like(scores)

    ap = average_precision_score(y_test, scores_norm)
    auc = roc_auc_score(y_test, scores_norm)
    print(f"  cont={cont:<5} AP={ap:.4f} AUC={auc:.4f} time={elapsed:.1f}s")
    results_b.append({"experiment": "B_contamination", "config": f"cont={cont}", "AP": ap, "AUC": auc, "time": elapsed})

# ============================================
# DENEY C: Univariate Column Anomaly (COPOD, HBOS, IQR)
# ============================================
print("\n" + "=" * 60)
print("  DENEY C: Univariate Column Anomaly Yontemleri")
print("=" * 60)

results_c = []

# C1: COPOD (domain+eng, cont=0.035)
print("\n  COPOD (domain+eng)...")
for cont in [0.01, 0.035]:
    t0 = time.time()
    model = COPOD(contamination=cont)
    model.fit(X3_tr)
    scores = model.decision_function(X3_te)
    elapsed = time.time() - t0

    mn, mx = scores.min(), scores.max()
    scores_norm = (scores - mn) / (mx - mn) if mx - mn > 1e-8 else np.zeros_like(scores)

    ap = average_precision_score(y_test, scores_norm)
    auc = roc_auc_score(y_test, scores_norm)
    print(f"    cont={cont:<5} AP={ap:.4f} AUC={auc:.4f} time={elapsed:.1f}s")
    results_c.append({"experiment": "C_univariate", "config": f"COPOD_cont={cont}", "AP": ap, "AUC": auc, "time": elapsed})

# C2: ECOD (domain+eng, cont=0.035)
print("\n  ECOD (domain+eng)...")
for cont in [0.01, 0.035]:
    t0 = time.time()
    model = ECOD(contamination=cont)
    model.fit(X3_tr)
    scores = model.decision_function(X3_te)
    elapsed = time.time() - t0

    mn, mx = scores.min(), scores.max()
    scores_norm = (scores - mn) / (mx - mn) if mx - mn > 1e-8 else np.zeros_like(scores)

    ap = average_precision_score(y_test, scores_norm)
    auc = roc_auc_score(y_test, scores_norm)
    print(f"    cont={cont:<5} AP={ap:.4f} AUC={auc:.4f} time={elapsed:.1f}s")
    results_c.append({"experiment": "C_univariate", "config": f"ECOD_cont={cont}", "AP": ap, "AUC": auc, "time": elapsed})

# C3: HBOS (domain+eng, cont=0.035)
print("\n  HBOS (domain+eng)...")
for cont in [0.01, 0.035]:
    t0 = time.time()
    model = HBOS(contamination=cont, n_bins="auto")
    model.fit(X3_tr)
    scores = model.decision_function(X3_te)
    elapsed = time.time() - t0

    mn, mx = scores.min(), scores.max()
    scores_norm = (scores - mn) / (mx - mn) if mx - mn > 1e-8 else np.zeros_like(scores)

    ap = average_precision_score(y_test, scores_norm)
    auc = roc_auc_score(y_test, scores_norm)
    print(f"    cont={cont:<5} AP={ap:.4f} AUC={auc:.4f} time={elapsed:.1f}s")
    results_c.append({"experiment": "C_univariate", "config": f"HBOS_cont={cont}", "AP": ap, "AUC": auc, "time": elapsed})

# C4: IQR per column (pure univariate)
print("\n  IQR per column (domain+eng)...")
t0 = time.time()
X3_train_df = train_df[domain_eng_cols].fillna(train_df[domain_eng_cols].median()).replace([np.inf, -np.inf], np.nan).fillna(0)
X3_test_df = test_df[domain_eng_cols].fillna(train_df[domain_eng_cols].median()).replace([np.inf, -np.inf], np.nan).fillna(0)

iqr_scores = np.zeros(len(X3_test_df))
for col in domain_eng_cols:
    series = X3_train_df[col]
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if iqr < 1e-8:
        continue
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    col_vals = X3_test_df[col].values
    below = np.maximum(lower - col_vals, 0)
    above = np.maximum(col_vals - upper, 0)
    col_score = (below + above) / (iqr + 1e-8)
    iqr_scores += col_score

elapsed = time.time() - t0
mn, mx = iqr_scores.min(), iqr_scores.max()
iqr_norm = (iqr_scores - mn) / (mx - mn) if mx - mn > 1e-8 else np.zeros_like(iqr_scores)

ap = average_precision_score(y_test, iqr_norm)
auc = roc_auc_score(y_test, iqr_norm)
print(f"    IQR-per-col AP={ap:.4f} AUC={auc:.4f} time={elapsed:.1f}s")
results_c.append({"experiment": "C_univariate", "config": "IQR_per_column", "AP": ap, "AUC": auc, "time": elapsed})

# C5: Z-score per column
print("\n  Z-score per column (domain+eng)...")
t0 = time.time()
z_scores = np.zeros(len(X3_test_df))
for col in domain_eng_cols:
    series = X3_train_df[col]
    mean = series.mean()
    std = series.std()
    if std < 1e-8:
        continue
    col_z = np.abs((X3_test_df[col].values - mean) / std)
    z_scores += col_z

elapsed = time.time() - t0
mn, mx = z_scores.min(), z_scores.max()
z_norm = (z_scores - mn) / (mx - mn) if mx - mn > 1e-8 else np.zeros_like(z_scores)

ap = average_precision_score(y_test, z_norm)
auc = roc_auc_score(y_test, z_norm)
print(f"    Z-score-per-col AP={ap:.4f} AUC={auc:.4f} time={elapsed:.1f}s")
results_c.append({"experiment": "C_univariate", "config": "Zscore_per_column", "AP": ap, "AUC": auc, "time": elapsed})

# ============================================
# DENEY D: COPOD ile farkli feature setleri
# ============================================
print("\n" + "=" * 60)
print("  DENEY D: COPOD ile Farkli Feature Setleri (cont=0.035)")
print("=" * 60)

results_d = []
for set_name, X_tr, X_te in [
    ("top30_var", X1_tr, X1_te),
    ("domain", X2_tr, X2_te),
    ("domain+eng", X3_tr, X3_te),
]:
    t0 = time.time()
    model = COPOD(contamination=0.035)
    model.fit(X_tr)
    scores = model.decision_function(X_te)
    elapsed = time.time() - t0

    mn, mx = scores.min(), scores.max()
    scores_norm = (scores - mn) / (mx - mn) if mx - mn > 1e-8 else np.zeros_like(scores)

    ap = average_precision_score(y_test, scores_norm)
    auc = roc_auc_score(y_test, scores_norm)
    print(f"  COPOD {set_name:<15} AP={ap:.4f} AUC={auc:.4f} time={elapsed:.1f}s")
    results_d.append({"experiment": "D_copod_sets", "config": f"COPOD_{set_name}", "AP": ap, "AUC": auc, "time": elapsed})

# ============================================
# TUM SONUCLAR
# ============================================
all_results = results_a + results_b + results_c + results_d
results_df = pd.DataFrame(all_results)
results_df = results_df.sort_values("AP", ascending=False).reset_index(drop=True)

print("\n" + "=" * 60)
print("  TUM SONUCLAR (AP'ye gore sirali)")
print("=" * 60)
print(f"\n  {'Config':<30} {'AP':>8} {'AUC':>8} {'Time':>8} Experiment")
print("  " + "-" * 75)
for _, row in results_df.iterrows():
    marker = " <<< BEST" if row["AP"] == results_df["AP"].max() else ""
    print(f"  {row['config']:<30} {row['AP']:>8.4f} {row['AUC']:>8.4f} {row['time']:>7.1f}s {row['experiment']}{marker}")

# ============================================
# GRAFIKLER
# ============================================
print("\nGrafikler ciziliyor...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Sol: Tum deneyler
subset = results_df.dropna(subset=["AP"]).sort_values("AP", ascending=True)
colors = []
for exp in subset["experiment"]:
    if "C_univariate" in exp:
        colors.append("coral")
    elif "A_feature" in exp:
        colors.append("steelblue")
    elif "B_contam" in exp:
        colors.append("lightgreen")
    else:
        colors.append("orange")

axes[0].barh(subset["config"], subset["AP"], color=colors)
axes[0].set_xlabel("AP (Average Precision)")
axes[0].set_title("Column Detector Improvement Experiments")
axes[0].grid(True, alpha=0.3, axis="x")
for i, (_, row) in enumerate(subset.iterrows()):
    axes[0].text(row["AP"] + 0.002, i, f'{row["AP"]:.4f}', va="center", fontsize=8)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="steelblue", label="A: Feature Set"),
    Patch(facecolor="lightgreen", label="B: Contamination"),
    Patch(facecolor="coral", label="C: Univariate Methods"),
    Patch(facecolor="orange", label="D: COPOD Feature Sets"),
]
axes[0].legend(handles=legend_elements, loc="lower right")

# Sag: Baseline vs En iyi
baseline_ap = results_a[0]["AP"]
best_ap = results_df["AP"].max()
best_config = results_df.loc[results_df["AP"].idxmax(), "config"]
axes[1].bar(["Baseline\n(IF top30_var)", f"Best\n({best_config})"], [baseline_ap, best_ap],
            color=["steelblue", "coral"])
axes[1].set_ylabel("AP (Average Precision)")
axes[1].set_title(f"Baseline vs Best: {best_ap/baseline_ap:.1f}x improvement")
axes[1].grid(True, alpha=0.3, axis="y")
for i, v in enumerate([baseline_ap, best_ap]):
    axes[1].text(i, v + 0.003, f'{v:.4f}', ha="center", fontsize=11)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "column_improvements.png", dpi=150)
plt.close()
print(f"  column_improvements.png kaydedildi")

# --- Kaydet ---
results_df.to_csv(OUTPUT_DIR / "column_improvements.csv", index=False)
print(f"  column_improvements.csv kaydedildi")

print("\n" + "=" * 60)
print("  COLUMN DETECTOR IYILESTIRME DENEYLERI TAMAMLANDI!")
print("=" * 60)

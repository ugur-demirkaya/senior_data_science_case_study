import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import joblib
from loguru import logger
from src.container import Container


def train_supervized(df_featured: pd.DataFrame, settings) -> None:
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score, average_precision_score

    try:
        import mlflow
        from mlflow.models import infer_signature
        mlflow_available = True
    except ImportError:
        mlflow_available = False

    mlflow_run = None
    if mlflow_available:
        mlflow.set_experiment("fraud_detection_supervized")
        mlflow_run = mlflow.start_run(run_name="xgboost_training")
        logger.info("MLflow: experiment tracking aktif (run_id=%s)", mlflow_run.info.run_id)

    model_path = settings.outputs_dir / "supervized_model.pkl"
    artifacts_path = settings.outputs_dir / "supervized_artifacts.pkl"

    drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
    y = df_featured["isFraud"].values
    X = df_featured.drop(columns=[c for c in drop_cols if c in df_featured.columns])

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

    high_null_cols = [c for c in num_cols if X[c].isnull().mean() > 0.95]
    X = X.drop(columns=high_null_cols)
    num_cols = [c for c in num_cols if c not in high_null_cols]

    median_values = X[num_cols].median().to_dict()
    X[num_cols] = X[num_cols].fillna(median_values)
    X[cat_cols] = X[cat_cols].fillna("missing")

    X["TransactionAmt_log"] = np.log1p(X["TransactionAmt"].fillna(0))

    freq_maps = {}
    for col in cat_cols:
        if X[col].nunique() > 3:
            freq_map = X[col].value_counts(normalize=True).to_dict()
            freq_maps[col] = freq_map
            X[f"{col}_freq"] = X[col].map(freq_map).fillna(0)

    X = X.drop(columns=cat_cols)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    feature_columns = X.columns.tolist()

    cutoff = df_featured["TransactionDT"].quantile(0.8)
    train_mask = df_featured["TransactionDT"] <= cutoff
    X_train = X[train_mask].reset_index(drop=True)
    y_train = y[train_mask]
    X_test = X[~train_mask].reset_index(drop=True)
    y_test = y[~train_mask]

    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    xgb_params = dict(
        objective="binary:logistic",
        eval_metric="auc",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbosity=0,
        early_stopping_rounds=50,
    )

    if mlflow_run:
        mlflow.log_params({k: v for k, v in xgb_params.items() if not isinstance(v, (list, dict))})
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        mlflow.log_param("feature_count", len(feature_columns))
        mlflow.log_param("scale_pos_weight", float(scale_pos))

    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    test_pred = xgb_model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_pred)
    test_ap = average_precision_score(y_test, test_pred)

    if mlflow_run:
        mlflow.log_metric("test_auc", float(test_auc))
        mlflow.log_metric("test_average_precision", float(test_ap))
        mlflow.log_metric("best_iteration", int(xgb_model.best_iteration))

    joblib.dump(xgb_model, model_path)
    joblib.dump({
        "feature_columns": feature_columns,
        "freq_maps": freq_maps,
        "median_values": median_values,
        "high_null_cols": high_null_cols,
        "cat_cols": cat_cols,
    }, artifacts_path)

    if mlflow_run:
        try:
            signature = infer_signature(X_test.head(100), xgb_model.predict_proba(X_test.head(100))[:, 1])
            mlflow.xgboost.log_model(
                xgb_model,
                artifact_path="xgboost_model",
                signature=signature,
                input_example=X_test.head(5),
            )
        except Exception as exc:
            logger.warning("MLflow: model log atlandi: %s", exc)
        mlflow.end_run()

    print(f"      XGBoost AUC: {test_auc:.4f}")
    print(f"      XGBoost AP (AUC-PR): {test_ap:.4f}")
    print(f"      Model: {model_path}")
    print(f"      Artifacts: {artifacts_path}")
    if mlflow_available:
        print(f"      MLflow: experiment 'fraud_detection_supervized' loglandi (mlflow ui)")


def run_pipeline():
    start = time.time()
    container = Container()
    settings = container.config()

    print("=" * 60)
    print("  FRAUD & ANOMALY DETECTION PIPELINE")
    print("=" * 60)

    # --- FAZ 1: Data Loading ---
    print("\n[1/6] Veri yukleme ve kalite raporu...")
    t0 = time.time()
    loader = container.data_loader()
    df = loader.load()
    report = loader.quality_report(df)
    print(f"      Shape: {df.shape}")
    print(f"      Null kolonlari (>50%): {report['high_null_columns']}")
    print(f"      Duplicate rows: {report['duplicate_rows']}")
    print(f"      Tamamlandi ({time.time()-t0:.1f}s)")

    # --- FAZ 2: Feature Engineering ---
    print("\n[2/6] Feature engineering (36 feature)...")
    t0 = time.time()
    fe = container.feature_engineer()
    df_featured = fe.build_all(df)
    fe.save_features(df_featured)
    new_cols = len(df_featured.columns) - len(df.columns)
    print(f"      Yeni feature sayisi: {new_cols}")
    print(f"      Featured shape: {df_featured.shape}")
    print(f"      Tamamlandi ({time.time()-t0:.1f}s)")

    # --- FAZ 3: Supervized Model Training ---
    model_path = settings.outputs_dir / "supervized_model.pkl"
    if model_path.exists():
        print("\n[3/6] Supervized model mevcut, egitim atlaniyor...")
    else:
        print("\n[3/6] Supervized model egitimi (XGBoost)...")
        t0 = time.time()
        train_supervized(df_featured, settings)
        print(f"      Tamamlandi ({time.time()-t0:.1f}s)")

    # --- FAZ 4: Anomaly Detection (5 katmanli) ---
    print("\n[4/6] Anomali tespiti (5 katmanli)...")
    t0 = time.time()
    ae = container.anomaly_engine()
    scores_df = ae.detect(df_featured)
    ae.save_results(
        df_featured[["TransactionID"]].assign(
            **{c: scores_df[c].values for c in scores_df.columns}
        )
    )
    print(f"      Anomaly score: mean={scores_df['anomaly_score'].mean():.4f}, "
          f"range=[{scores_df['anomaly_score'].min():.4f}, {scores_df['anomaly_score'].max():.4f}]")
    if "isFraud" in df_featured.columns:
        combined = scores_df.copy()
        combined["isFraud"] = df_featured["isFraud"].values
        fraud_m = combined[combined["isFraud"]==1]["anomaly_score"].mean()
        norm_m = combined[combined["isFraud"]==0]["anomaly_score"].mean()
        print(f"      Fraud mean: {fraud_m:.4f}, Normal mean: {norm_m:.4f}, Separation: {fraud_m-norm_m:.4f}")
    if "anomaly_supervized" in scores_df.columns:
        sup_fraud = scores_df.loc[df_featured["isFraud"]==1, "anomaly_supervized"].mean() if "isFraud" in df_featured.columns else 0
        sup_norm = scores_df.loc[df_featured["isFraud"]==0, "anomaly_supervized"].mean() if "isFraud" in df_featured.columns else 0
        print(f"      Supervized: fraud={sup_fraud:.4f}, normal={sup_norm:.4f}")
    print(f"      Tamamlandi ({time.time()-t0:.1f}s)")

    # --- FAZ 5: Context Adjustment ---
    print("\n[5/6] Context adjustment (6 adjuster)...")
    t0 = time.time()
    ce = container.context_engine()
    context_result = ce.adjust(df_featured, scores_df["anomaly_score"])
    context_result.insert(0, "TransactionID", df_featured["TransactionID"].values)
    if "isFraud" in df_featured.columns:
        context_result.insert(1, "isFraud", df_featured["isFraud"].values)
    ce.save_results(context_result)
    print(f"      Adjustment range: [{context_result['context_adjustment'].min():.4f}, "
          f"{context_result['context_adjustment'].max():.4f}]")
    print(f"      Adjusted score mean: {context_result['anomaly_score_adjusted'].mean():.4f}")
    print(f"      Tamamlandi ({time.time()-t0:.1f}s)")

    # --- FAZ 6: Rule Evaluation ---
    print("\n[6/6] Rule evaluation (10 kural)...")
    t0 = time.time()
    re = container.rule_engine()
    rule_result = re.evaluate_with_score(df_featured, context_result["anomaly_score_adjusted"])
    rule_result.insert(0, "TransactionID", df_featured["TransactionID"].values)
    if "isFraud" in df_featured.columns:
        rule_result.insert(1, "isFraud", df_featured["isFraud"].values)
    re.save_results(rule_result)
    triggered = int((rule_result["rules_triggered_count"] > 0).sum())
    print(f"      Final score mean: {rule_result['anomaly_score_final'].mean():.4f}")
    print(f"      Kural tetiklenen islem: {triggered}")
    rule_hits = {}
    for col in [c for c in rule_result.columns if c.startswith("rule_R")]:
        hits = int((rule_result[col] > 0).sum())
        if hits > 0:
            rule_hits[col] = hits
    for k, v in sorted(rule_hits.items()):
        print(f"      {k}: {v} hits")
    print(f"      Tamamlandi ({time.time()-t0:.1f}s)")

    total = time.time() - start
    print("\n" + "=" * 60)
    print(f"  PIPELINE TAMAMLANDI ({total:.1f}s)")
    print("=" * 60)
    print(f"\nCikti dosyalari:")
    print(f"  {settings.processed_dir / 'merged_data.parquet'}")
    print(f"  {settings.processed_dir / 'featured_data.parquet'}")
    print(f"  {settings.outputs_dir / 'supervized_model.pkl'}")
    print(f"  {settings.outputs_dir / 'supervized_artifacts.pkl'}")
    print(f"  {settings.outputs_dir / 'anomaly_scores.parquet'}")
    print(f"  {settings.outputs_dir / 'context_adjusted_scores.parquet'}")
    print(f"  {settings.outputs_dir / 'rule_evaluation.parquet'}")
    print(f"\nAPI baslatmak icin (proje kök dizininden):")
    print(f"  python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --app-dir .")


if __name__ == "__main__":
    run_pipeline()

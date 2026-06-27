"""
Evidently ile Data Drift ve Model Performance Raporu

Evidently yuklu/dePython-3.12-uyumlu ise onu kullanir, degilse
geleneksel PSI (Population Stability Index) ile manuel HTML rapor uretir.

Kullanim:
    python scripts/run_drift_report.py

Cikti:
    data/outputs/drift_report.html  - Interactive HTML rapor
    data/outputs/drift_summary.json - JSON ozet (PSI degerleri)
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from loguru import logger


def _psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    expected = expected.dropna()
    actual = actual.dropna()
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    lo = min(expected.min(), actual.min())
    hi = max(expected.max(), actual.max())
    if lo == hi:
        return 0.0
    breakpoints = np.linspace(lo, hi, bins + 1)
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    expected_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_pct = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    expected_pct = np.where(expected_pct == 0, 0.0001, expected_pct)
    actual_pct = np.where(actual_pct == 0, 0.0001, actual_pct)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def _try_evidently(reference_data, current_data, report_path):
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
    except Exception as exc:
        logger.info(f"Evidently kullanilamadi ({type(exc).__name__}), manuel rapor uretilecek")
        return False
    try:
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_data, current_data=current_data)
        report.save_html(str(report_path))
        logger.info("Evidently HTML rapor kaydedildi")
        return True
    except Exception as exc:
        logger.warning(f"Evidently raporu olusturulamadi: {exc}")
        return False


def _manual_html_report(metrics, drifted_cols, report_path, n_total):
    css = """
    body{font-family:Arial,sans-serif;margin:20px;background:#f5f7fa;color:#222;}
    table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px;background:#fff;}
    th,td{border:1px solid #d0d7de;padding:8px;text-align:left;}
    th{background:#4a6cf7;color:#fff;}
    tr:nth-child(even){background:#f6f8fa;}
    .drift{background:#ffe4e4!important;}
    .ok{background:#e4ffe9!important;}
    .container{max-width:1100px;margin:0 auto;}
    .badge{display:inline-block;padding:3px 10px;border-radius:4px;font-weight:bold;font-size:11px;}
    .red{background:#ff4444;color:#fff;} .green{background:#22b14c;color:#fff;} .yellow{background:#ffa500;color:#fff;}
    .title{margin-bottom:0;} .subtitle{color:#666;margin-top:6px;}
    """
    rows = []
    for col, m in sorted(metrics.items(), key=lambda kv: -kv[1]["psi"]):
        color_class = "drift" if m["drift_detected"] else ("yellow" if m["psi"] > 0.1 else "ok")
        badge = ('<span class="badge red">DRIFT</span>' if m["drift_detected"]
                 else '<span class="badge green">OK</span>' if m["psi"] <= 0.1
                 else '<span class="badge yellow">MILD</span>')
        mean_str = f"{m['train_mean']:.3f} &rarr; {m['test_mean']:.3f}"
        delta = f"{m['mean_diff']:+.3f}"
        rows.append(f"<tr class='{color_class}'><td>{col}</td><td>{m['psi']:.4f}</td>"
                    f"<td>{badge}</td><td>{mean_str}</td><td>{delta}</td>"
                    f"<td>{m['train_std']:.3f}</td><td>{m['test_std']:.3f}</td></tr>")
    html = f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8">
<title>Drift Raporu</title><style>{css}</style></head>
<body><div class="container">
<h2 class="title">Veri Drift Raporu (PSI)</h2>
<p class="subtitle">Toplam {n_total} feature &middot; {len(drifted_cols)} drift tespit edildi &middot; PSI &gt; 0.2 = drift</p>
<table><tr><th>Kolon</th><th>PSI</th><th>Durum</th><th>Mean (train&rarr;test)</th>
<th>Mean Delta</th><th>Std (train)</th><th>Std (test)</th></tr>
{''.join(rows)}
</table></div></body></html>"""
    report_path.write_text(html, encoding="utf-8")
    logger.info(f"Manuel HTML rapor kaydedildi: {report_path}")


def run_drift_report():
    from src.container import Container

    container = Container()
    settings = container.config()

    featured_path = settings.processed_dir / "featured_data.parquet"
    if not featured_path.exists():
        logger.error("Featured data bulunamadi: %s", featured_path)
        logger.error("Once pipeline'i calistirin: python scripts/run_pipeline.py")
        return

    logger.info("Featured data yukleniyor...")
    df = pd.read_parquet(featured_path)

    cutoff = df["TransactionDT"].quantile(0.8)
    train_df = df[df["TransactionDT"] <= cutoff].copy()
    test_df = df[df["TransactionDT"] > cutoff].copy()
    logger.info(f"Train: {len(train_df)} | Test: {len(test_df)}")

    sample_n = 5000
    reference = train_df.sample(n=min(sample_n, len(train_df)), random_state=42)
    current = test_df.sample(n=min(sample_n, len(test_df)), random_state=42)

    numeric_cols = reference.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ["TransactionID", "TransactionDT", "isFraud"]
    numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
    reference_data = reference[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    current_data = current[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    report_path = settings.outputs_dir / "drift_report.html"
    summary_path = settings.outputs_dir / "drift_summary.json"

    logger.info("Draft raporu olusturuluyor...")

    drift_metrics = {}
    for col in numeric_cols:
        psi = _psi(reference_data[col], current_data[col])
        drift_metrics[col] = {
            "train_mean": round(float(reference_data[col].mean()), 4),
            "test_mean": round(float(current_data[col].mean()), 4),
            "mean_diff": round(float(current_data[col].mean() - reference_data[col].mean()), 4),
            "train_std": round(float(reference_data[col].std()), 4),
            "test_std": round(float(current_data[col].std()), 4),
            "psi": round(psi, 4),
            "drift_detected": bool(psi > 0.2),
        }

    drifted_cols = [c for c, m in drift_metrics.items() if m["drift_detected"]]

    evidently_ok = _try_evidently(reference_data, current_data, report_path)
    if not evidently_ok:
        _manual_html_report(drift_metrics, drifted_cols, report_path, len(numeric_cols))

    summary = {
        "total_features_checked": len(numeric_cols),
        "features_drifted": len(drifted_cols),
        "drifted_columns": drifted_cols,
        "drift_threshold_psi": 0.2,
        "report_engine": "evidently" if evidently_ok else "manual_psi",
        "metrics": drift_metrics,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"JSON ozet: {summary_path}")

    print("\n" + "=" * 60)
    print("  DRIFT RAPORU TAMAMLANDI")
    print("=" * 60)
    print(f"  HTML: {report_path}")
    print(f"  JSON: {summary_path}")
    print(f"  Rapor motoru: {'Evidently' if evidently_ok else 'Manuel PSI (Evidently py3.12 uyumsuz)'}")
    print(f"\n  Drift tespit edilen kolonlar ({len(drifted_cols)}/{len(numeric_cols)}):")
    for c in drifted_cols[:10]:
        print(f"    - {c} (PSI={drift_metrics[c]['psi']})")
    if not drifted_cols:
        print("    - Drift tespit edilmedi (PSI < 0.2)")
    print("\n  Not: PSI > 0.2 = drift, 0.1-0.2 = mild drift")
    print("  mlflow ui ile training run'lari goruntuleyebilirsiniz.")


if __name__ == "__main__":
    run_drift_report()
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
import json
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs" / "ml_experiments"

print("=" * 60)
print("  HÜCRE 7: ÇIKARIM VE MİMARİ ENTEGRASYON PLANI")
print("=" * 60)

# --- Sonuçları Yükle ---
with open(OUTPUT_DIR / "baseline_results.pkl", 'rb') as f:
    baseline = pickle.load(f)

with open(OUTPUT_DIR / "comparison_results.pkl", 'rb') as f:
    comparison = pickle.load(f)

with open(OUTPUT_DIR / "optimal_thresholds.pkl", 'rb') as f:
    thresholds = pickle.load(f)

with open(OUTPUT_DIR / "best_alpha.pkl", 'rb') as f:
    best_alpha_data = pickle.load(f)

# ============================================
# SONUÇ ÖZETİ
# ============================================
print("\n" + "=" * 60)
print("  1. SONUÇ ÖZETİ")
print("=" * 60)

print("\n--- Supervized Modeller ---")
for name, r in baseline.items():
    print(f"  {name:<12} CV AUC={r['cv_auc']:.4f} Test AUC={r['test_auc']:.4f} Test AP={r['test_ap']:.4f}")

print("\n--- Unsupervised vs Supervized ---")
for name, r in sorted(comparison.items(), key=lambda x: -x[1]['auc']):
    print(f"  {name:<25} AUC={r['auc']:.4f} Sep={r['separation']:+.4f}")

print(f"\n--- Optimal Thresholds ---")
print(f"  F1-optimal:    {thresholds['f1_optimal']:.4f} (F1={thresholds['f1_score']:.4f})")
print(f"  Cost-optimal:  {thresholds['cost_optimal']:.4f}")

print(f"\n--- Best Ensemble ---")
print(f"  α = {best_alpha_data['alpha']:.1f} (unsupervised weight)")
print(f"  AUC = {best_alpha_data['results']['auc']:.4f}")

# ============================================
# ANAHTAR BULGULAR
# ============================================
print("\n" + "=" * 60)
print("  2. ANAHTAR BULGULAR")
print("=" * 60)

supervized_auc = max(r['test_auc'] for r in baseline.values())
unsupervised_auc = comparison['Final (rules)']['auc']
improvement = supervized_auc - unsupervised_auc

print(f"""
1. UNSUPERVIZED → SUPERVIZED İYİLEŞME:
   - Unsupervised AUC:  {unsupervised_auc:.4f}
   - Supervized AUC:    {supervized_auc:.4f}
   - İyileşme:          +{improvement:.4f} ({improvement/max(0.001,unsupervised_auc)*100:.1f}%)

2. SEPARATION:
   - Unsupervised: {comparison['Final (rules)']['separation']:+.4f} (NEGATİF = ters)
   - Supervized:   {comparison['Supervized']['separation']:+.4f}
   - Supervized ile separation POZİTİF → fraud daha yüksek skor alıyor

3. ENSEMBLE:
   - Best α = {best_alpha_data['alpha']:.1f}
   - {'Supervized tek başına yeterli, ensemble ek kazanç sağlamıyor' if best_alpha_data['alpha'] == 0.0 else 'Unsupervised + Supervized ensemble en iyi sonuç' if best_alpha_data['alpha'] > 0.0 and best_alpha_data['results']['auc'] > supervized_auc else 'Supervized ağırlıklı ensemble en iyi'}
""")

# ============================================
# MİMARİ ENTEGRASYON PLANI
# ============================================
print("=" * 60)
print("  3. MİMARİ ENTEGRASYON PLANI")
print("=" * 60)

print("""
DEĞİŞECEK DOSYALAR:
━━━━━━━━━━━━━━━━━━━━

1. src/anomaly/detectors.py
   + class SupervizedDetector(BaseDetector):
       def __init__(self, model_path, settings):
           self.model = joblib.load(model_path)
           self.feature_cols = [...]  # model'in beklediği kolonlar
       
       def detect(self, df: pd.DataFrame) -> pd.Series:
           X = df[self.feature_cols].fillna(0)
           proba = self.model.predict_proba(X)[:, 1]
           return pd.Series(proba, index=df.index, name='anomaly_supervized')

2. src/anomaly/engine.py
   def _setup_detectors(self):
       self.detectors = [
           ColumnDetector(...),
           MultivariateDetector(...),
           EntityDetector(...),
           TemporalDetector(...),
           SupervizedDetector(model_path, self.settings),  # ← YENİ
       ]

3. src/anomaly/aggregator.py
   weights = {
       'column': 0.10,      # 0.15 → 0.10
       'multivariate': 0.10, # 0.35 → 0.10
       'entity': 0.10,       # 0.30 → 0.10
       'temporal': 0.10,     # 0.20 → 0.10
       'supervized': 0.60,   # ← YENİ (en yüksek ağırlık)
   }

4. scripts/run_pipeline.py
   - Supervized model eğitimini FAZ 3.5 olarak ekle
   - Modeli data/outputs/supervized_model.pkl olarak kaydet

DEĞİŞMEYECEK DOSYALAR:
━━━━━━━━━━━━━━━━━━━━━━━
✅ src/container.py          → DI yapısı aynı
✅ src/context/              → Context engine aynı
✅ src/rules/                → Rule engine aynı
✅ src/rag/                  → RAG pipeline aynı
✅ src/agents/               → Multi-agent aynı
✅ src/api/                  → API aynı (pre-computed lookup)
✅ config/fraud_rules.yaml   → Kurallar aynı
✅ config/knowledge_base/    → Knowledge base aynı

SONUÇ: Sadece 1 yeni dosya (SupervizedDetector) + 2 dosyada küçük güncelleme
       Kalan 15+ dosya DOKUNULMADAN KALIR
""")

# --- JSON rapor ---
report = {
    'baseline': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv 
                     for kk, vv in v.items()} for k, v in baseline.items()},
    'comparison': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv 
                       for kk, vv in v.items()} for k, v in comparison.items()},
    'thresholds': {k: float(v) for k, v in thresholds.items()},
    'best_alpha': float(best_alpha_data['alpha']),
    'improvement': float(improvement),
}

with open(OUTPUT_DIR / "experiment_report.json", 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"Rapor kaydedildi: {OUTPUT_DIR / 'experiment_report.json'}")
print("\n✅ Tüm deneyler tamamlandı! Çıkarım hazır.")

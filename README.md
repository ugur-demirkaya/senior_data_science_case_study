# Fraud & Anomali Tespit Platformu

IEEE-CIS Fraud Detection veri seti üzerinde çok katmanlı anomali tespiti, kural motoru, RAG ve multi-agent AI yapısı kullanan kapsamlı bir dolandırıcılık tespit platformu.

## Proje Özeti

Bu proje, LOGO SDS case study kapsamında geliştirilmiş olup aşağıdaki bileşenleri içermektedir:

- **Veri Yükleme & Profiling:** Transaction ve identity veri setlerinin birleştirilmesi, null/kalite analizi, outlier tespiti
- **Feature Engineering:** 36 adet temporal, entity, relational ve context feature üretimi (data leakage önlemli)
- **Çok Katmanlı Anomali Detection:** Column, Multivariate, Entity, Temporal ve SupervizedDetector (XGBoost) katmanları (Strategy pattern)
- **Supervised ML:** XGBoost ile time-based split, SHAP feature importance, threshold optimizasyonu
- **Score Aggregation:** MinMax normalizasyon + weighted aggregation (5 katman)
- **Context Adjust Engine:** 6 context adjuster ile false positive azaltımı
- **YAML Rule Engine:** 10 yapılandırılabilir kural, 3 öncelik seviyesi, conflict resolution
- **RAG Pipeline:** ChromaDB + sentence-transformers + Ollama LLM ile knowledge base sorgulama
- **Multi-Agent AI:** 5 agent, MessageBus, agent-to-agent iletişim, LLM tabanlı görev devretme
- **FastAPI Servis:** 5 endpoint ile production-ready API

## Gereksinimler

- Python 3.12+
- Ollama (local LLM)
- 8GB+ RAM (modeller için)
- Kaggle API (veri seti indirme)

## Kurulum

### 1. Repoyu Klonlayın

```bash
git clone <repo-url>
cd sds_case_study
```

### 2. Python Bağımlılıklarını Yükleyin

```bash
pip install -r requirements.txt
```

### 3. Ollama Modellerini İndirin

```bash
# Orchestrator modeli
ollama pull gemma4:e2b

# Worker modelleri
ollama pull qwen2.5:1.5b
ollama pull gemma3:1b
```

### 4. Veri Setini İndirin

Kaggle API token'ınızı `~/.kaggle/` dizinine yerleştirin:

```bash
kaggle competitions download -c ieee-fraud-detection
```

CSV dosyalarını `data/raw/` dizinine çıkarın:
- `train_transaction.csv`
- `train_identity.csv`

> **Not:** CSV dosyaları pipeline ilk çalıştırmada `DataLoader` tarafından otomatik olarak Parquet formatına dönüştürülür (`merged_data.parquet`). Sonraki çalıştırmalarda Parquet dosyası öncelikli okunur.

### 5. Ortam Değişkenleri

`.env.example` dosyasını `.env` olarak kopyalayın:

```bash
copy .env.example .env
```

## Çalıştırma Adımları

### Seçenek 1: Tam Pipeline (Script ile)

```bash
python scripts/run_pipeline.py
```

Bu script sunları sırayla çalıştırır: veri yükleme, feature engineering, supervised model eğitimi, anomali tespiti (5 katman), context adjustment ve rule evaluation. Supervised model dosyası mevcutsa eğitim adımı otomatik atlanır.

### Seçenek 2: Multi-Agent Pipeline (Python ile)

```python
from src.container import Container

container = Container()
orchestrator = container.orchestrator()

# Tam pipeline çalıştır
results = orchestrator.run_full_pipeline()

# Tek bir transaction'ı açıkla
explanation = orchestrator.run_explain(
    transaction_info={"TransactionAmt": 500},
    anomaly_score=0.6,
    rule_explanation="R002: Velocity Attack",
)
```

### Seçenek 3: API Server

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

API dokümantasyonu: `http://localhost:8000/docs`

## API Endpoint'leri

### Anomali Skorlama

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": 2987000}'
```

Yanıt:
```json
{
  "transaction_id": 2987000,
  "anomaly_score": 0.22,
  "context_adjustment": -0.05,
  "adjusted_score": 0.17,
  "final_score": 0.27,
  "risk_level": "low",
  "layer_scores": {
    "column": 0.15,
    "multivariate": 0.28,
    "entity": 0.22,
    "temporal": 0.18,
    "supervized": 0.12
  }
}
```

### Açıklanabilirlik

```bash
curl -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": 2987000,
    "anomaly_score": 0.6,
    "rule_explanation": "R002: Velocity Attack",
    "context_explanation": "Gece saatinde işlem"
  }'
```

Yanıt:
```json
{
  "explanation": "Bu işlem şüpheli olarak işaretlenmiştir...",
  "rag_answer": "Velocity saldırısı tespit edildi...",
  "llm_summary": "Anomaly score: 0.6000 - R002 kuralı tetiklendi...",
  "sources": ["experimental_rules.md", "fraud_policy.md"]
}
```

### Kural Değerlendirme

```bash
curl -X POST http://localhost:8000/rules/evaluate \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": 2987000}'
```

Yanıt:
```json
{
  "transaction_id": 2987000,
  "anomaly_score_raw": 0.22,
  "anomaly_score_adjusted": 0.17,
  "final_score": 0.27,
  "rules_triggered": [
    {"rule_id": "R002", "boost": 0.20}
  ],
  "rules_triggered_count": 1,
  "conflict_resolution": "max_boost"
}
```

### RAG Sorgulama

```bash
curl -X POST http://localhost:8000/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Velocity saldırısı nedir?"}'
```

Yanıt:
```json
{
  "query": "Velocity saldırısı nedir?",
  "answer": "Velocity saldırıları, aynı karttan kısa sürede yapılan...",
  "sources": ["fraud_policy.md", "anomaly_guidelines.md"],
  "reasoning_steps": []
}
```

### Sistem Durumu

```bash
curl http://localhost:8000/health
```

## Proje Yapısı

```
sds_case_study/
├── config/
│   ├── settings.py              # Pydantic BaseSettings (model, path, weight config)
│   ├── fraud_rules.yaml         # 10 YAML kural tanımı
│   └── knowledge_base/
│       ├── fraud_policy.md      # Dolandırıcılık politikası (RAG kaynağı)
│       ├── anomaly_guidelines.md # Anomali yönergeleri (RAG kaynağı)
│       └── experimental_rules.md # Deneysel kurallar (RAG kaynağı)
├── src/
│   ├── container.py             # DI Container (dependency_injector)
│   ├── data/
│   │   ├── loader.py            # Veri yükleme, birleştirme, kalite analizi
│   │   └── profiler.py          # Outlier, dağılım, ilişki analizi
│   ├── features/
│   │   └── engineer.py          # 36 feature üretimi (data leakage önlemli)
│   ├── anomaly/
│   │   ├── detectors.py         # 5 Strategy pattern detector (Column, Multivariate, Entity, Temporal, Supervized)
│   │   ├── aggregator.py        # MinMax + weighted aggregation (5 katman)
│   │   └── engine.py            # AnomalyEngine pipeline facade
│   ├── context/
│   │   ├── adjusters.py         # 6 context adjuster
│   │   └── engine.py            # ContextEngine composite
│   ├── rules/
│   │   ├── evaluator.py         # YAML rule parser + evaluator
│   │   └── engine.py            # RuleEngine facade
│   ├── rag/
│   │   └── pipeline.py          # ChromaDB + Ollama RAG pipeline
│   ├── agents/
│   │   ├── message_bus.py       # Pub/sub mesajlaşma sistemi
│   │   └── orchestrator.py      # 5 agent + LLM delegation + parallel execution
│   └── api/
│       ├── main.py              # FastAPI endpoint'leri
│       └── schemas.py           # Pydantic request/response modelleri
├── scripts/
│   └── run_pipeline.py          # 6 FAZ pipeline (data→features→supervised→anomaly→context→rules)
├── notebooks/
│   ├── 01_data_prep.py          # Time-based split, null handling, freq encoding
│   ├── 02_baseline_models.py    # LightGBM + XGBoost 5-fold CV
│   ├── 03_shap_importance.py    # SHAP TreeExplainer, top-20 features
│   ├── 04_threshold_optimization.py  # PR curve, cost-sensitive threshold
│   ├── 05_comparison.py         # Unsupervised vs Supervized AUC/AP comparison
│   ├── 06_ensemble.py           # Alpha sweep (unsup+sup ensemble)
│   ├── 07_conclusion.py         # Summary + architecture integration plan
│   ├── 08_threshold_analysis.py # Final score threshold analizi (AP, Precision@K)
│   ├── 09_unsupervised_experiments.py # IF katmanları deneyi (Column, Multivariate, Entity, Temporal)
│   ├── 10_column_detector_improvements.py # COPOD, Elliptic Envelope, DBSCAN karşılaştırma
│   ├── 11_roc_pr_curves.py        # ROC/PR eğrileri (7 katman)
│   ├── 12_rag_test.py            # RAG pipeline sorgu testi
│   └── 13_agent_test.py          # Agent sistemi birim testi (17/17 PASSED)
├── data/
│   ├── raw/                     # Orijinal CSV dosyaları
│   ├── processed/               # Parquet formatında işlenmiş veri
│   ├── outputs/                 # Anomali skorları, profiling sonuçları
│   └── chroma_db/               # ChromaDB vektör veritabanı
├── requirements.txt
├── .env.example
├── TECHNICAL_DOC.md             # Teknik dokümantasyon
└── README.md                    # Bu dosya
```

## Kullanılan Teknolojiler

| Teknoloji | Kullanım Amacı |
|-----------|---------------|
| Python 3.12 | Ana programlama dili |
| pandas, numpy | Veri işleme |
| scikit-learn | IsolationForest, RobustScaler, train_test_split |
| xgboost | SupervizedDetector (XGBoost classifier) |
| shap | Feature importance (TreeExplainer) |
| joblib | Model serialization |
| ChromaDB | Vektör veritabanı (RAG) |
| sentence-transformers | Embedding üretimi |
| Ollama | Local LLM (gemma4:e2b, qwen2.5:1.5b, gemma3:1b) |
| FastAPI + Uvicorn | API servisleştirme |
| Pydantic | Veri doğrulama ve settings |
| dependency_injector | DI Container |
| PyYAML | Kural dosyası okuma |
| loguru | Logging |
| scipy | İstatistiksel analiz |

## Model Sonuçları

**Not:** Veri %3.5 fraud oranıyla yüksek derecede dengesiz olduğundan **AP (AUC-PR)** birincil metrik olarak kullanılmıştır. AUC-ROC dengesiz veride yanıltıcıdır — referans olarak verilmiştir.

### Per-Katman Performans (Test Set — Time-based Split)

| Katman | AP (AUC-PR) | AUC-ROC (ref) |
|--------|-------------|---------------|
| Column | 0.088 | 0.723 |
| Multivariate | 0.053 | 0.622 |
| Entity | 0.049 | 0.576 |
| Temporal | 0.042 | 0.552 |
| **Supervized (XGBoost)** | **0.556** | 0.919 |

### Aggregated Skor Performansı (Test Set)

| Skor | AP (AUC-PR) | AUC-ROC (ref) | Separation |
|------|-------------|---------------|------------|
| 4 katman unsupervised | 0.061 | 0.646 | +0.050 |
| 5 katman (sup=0.55) | 0.232 | 0.830 | +0.349 |
| Supervized tek başına | 0.556 | 0.919 | +0.533 |

### Threshold Analizi (Final Score — Test Set)

| Senaryo | Threshold | Recall | Precision | Yorum |
|---------|-----------|--------|-----------|-------|
| F1-optimal | 0.71 | %31 | %31 | Dengeli |
| Cost-optimal (FN:FP=10:1) | 0.50 | %57 | %18 | Kaçan fraud pahalıysa |
| Precision@1000 | — | %12 | %48 | İnceleme kapasitesi sınırlıysa |

### Supervized Model Detayları

| Model | Test AP | Test AUC (ref) | CV AUC |
|-------|---------|----------------|--------|
| LightGBM | 0.550 | 0.908 | 0.961 |
| **XGBoost** | **0.556** | 0.919 | 0.963 |

### Ağırlıklar

| Katman | Ağırlık | Tek Başına AP | Gerekçe |
|--------|---------|---------------|---------|
| column | 0.10 | 0.088 | Tek kolon anomalisi zayıf sinyal |
| multivariate | 0.15 | 0.053 | Orta sinyal, IF 200 estimator |
| entity | 0.10 | 0.049 | Davranış sapması, destekleyici |
| temporal | 0.10 | 0.042 | Zaman faktörü, destekleyici |
| **supervized** | **0.55** | **0.556** | En güçlü sinyal, karar verici |

Ağırlıklar grid search ile doğrulanmıştır (sup=0.95 AUC-optimal ama bilerek 0.55 seçilmiştir — açıklanabilirlik ve production dayanıklılığı için).

## Tasarım Desenleri

| Desen | Kullanım Yeri |
|-------|--------------|
| Strategy | Anomali detection katmanları (BaseDetector + 5 Strategy) |
| Composite | Context adjuster'lar (BaseAdjuster) |
| Facade | AnomalyEngine, ContextEngine, RuleEngine |
| Observer/Pub-Sub | MessageBus (agent iletişimi) |
| Dependency Injection | Container (dependency_injector) |

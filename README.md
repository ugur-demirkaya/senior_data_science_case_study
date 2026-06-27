# 🛡️ Fraud & Anomaly Detection Platform

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

A production-grade **multi-layer fraud & anomaly detection platform** built on the IEEE-CIS dataset, featuring supervised ML, context-aware rules, vectorized YAML rule engine, RAG (Retrieval-Augmented Generation) with local LLM, and a multi-agent orchestration system — all running on local infrastructure with zero paid API dependency.

> Designed as a reference architecture for **real-time fraud detection in ERP / financial systems**.

---

## ⚡ Key Highlights

| | |
|---|---|
| **5-layer anomaly detection** | Column/Multivariate (Isolation Forest) + Entity/Temporal (rule-based) + Supervized (XGBoost) |
| **Vectorized rule engine** | 140 s → **0.12 s** on 590K rows (~1170× speedup) using NumPy boolean masking |
| **MLOps-ready** | MLflow experiment tracking, model registry, XGBoost signature logging |
| **Drift monitoring** | Evidently + manual PSI fallback (Evidently has known Python 3.12 issue) |
| **RAG pipeline** | ChromaDB + sentence-transformers + Ollama (gemma4:e2b) — fully local |
| **Multi-agent system** | 5 agents, MessageBus pub/sub, LLM-based task delegation |
| **FastAPI + Streamlit** | 5 API endpoints + interactive demo UI |
| **Clean architecture** | Strategy, Composite, Facade, Observer, DI Container, Template Method |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Streamlit Demo UI          FastAPI (5 endpoints)               │
│  (port 8501)                 (port 8000)                        │
└──────────────────┬─────────────────────────┬────────────────────┘
                   │                         │
                   ▼                         ▼
┌──────────────────────────────────────────────────────────────┐
│           AnomalyEngine (Facade + Strategy)                 │
│  ┌──────────┬──────────┬────────┬────────┬──────────────┐    │
│  │ Column   │ Multi-   │ Entity │Temporal│ Supervized   │    │
│  │ Detector │ variate  │Detector│Detector│ (XGBoost)    │    │
│  │ (IF)     │ (IF)     │(Rule)  │(Rule)  │              │    │
│  └──────────┴──────────┴────────┴────────┴──────────────┘    │
└─────────────────────────┬────────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────────┐
│  ContextEngine (Composite)    RuleEngine (Vectorized YAML)   │
│  6 adjusters                  10 rules, max_boost resolution  │
└─────────────────────────┬────────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────────┐
│  RAG Pipeline                Multi-Agent System              │
│  ChromaDB + Ollama           5 agents + MessageBus            │
└──────────────────────────────────────────────────────────────┘
                          │
                          ▼
                DI Container (dependency_injector)
```

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| **Dataset** | 590,540 transactions × 434 columns |
| **Fraud rate** | 3.5% (heavily imbalanced) |
| **Supervized AP (test set)** | **0.556** |
| **Supervized AUC-ROC** | 0.919 |
| **Full pipeline separation** | 0.434 |
| **Rule engine speed (590K rows)** | 0.12 s (was 140 s) |
| **API response time** | < 50 ms (pre-computed cache) |
| **RAG retrieval accuracy** | 8/8 general, 2/4 experimental (Turkish weakness documented) |

See [TECHNICAL_DOC.md](TECHNICAL_DOC.md) for detailed analysis and trade-off discussions.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com/) installed and running
- 8 GB+ RAM (for Ollama models)
- [Kaggle API](https://www.kaggle.com/docs/api) credentials (for dataset)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/fraud-detection-platform.git
cd fraud-detection-platform

# 2. Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull Ollama models
ollama pull gemma4:e2b          # Orchestrator
ollama pull qwen2.5:1.5b        # Worker (small)
ollama pull gemma3:1b           # Worker (medium)
```

### Download Dataset

```bash
# Place your Kaggle API key at ~/.kaggle/kaggle.json
kaggle competitions download -c ieee-fraud-detection
unzip ieee-fraud-detection.zip -d data/raw/
```

### Run the Pipeline

```bash
# 1. Execute the full pipeline (~10 min on CPU)
python scripts/run_pipeline.py

# 2. Generate drift report
python scripts/run_drift_report.py

# 3. Start all services (3 separate windows on Windows)
scripts\start_all.bat          # Windows
bash scripts/start_all.sh      # Bash
```

### Access Points

| Service | URL |
|---------|-----|
| Streamlit Demo UI | http://localhost:8501 |
| FastAPI Docs (Swagger) | http://localhost:8000/docs |
| MLflow Tracking UI | http://localhost:5000 |
| Drift Report | `data/outputs/drift_report.html` (open in browser) |

---

## 🧪 Manual Run (Step by Step)

```bash
# Terminal 1 — FastAPI
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — MLflow UI
mlflow ui --host 127.0.0.1 --port 5000

# Terminal 3 — Streamlit
streamlit run streamlit_app.py
```

---

## 📁 Project Structure

```
fraud-detection-platform/
├── config/
│   ├── settings.py                 # Pydantic settings
│   ├── fraud_rules.yaml            # 10 business rules
│   └── knowledge_base/             # RAG knowledge base (3 docs)
│       ├── fraud_policy.md
│       ├── anomaly_guidelines.md
│       └── experimental_rules.md   # Fictional rules for RAG test
├── src/
│   ├── container.py                # DI Container (dependency_injector)
│   ├── data/                       # DataLoader + DataProfiler
│   ├── features/                   # FeatureEngineer (36 features)
│   ├── anomaly/                    # 5-layer detection engine
│   ├── context/                    # 6 context adjusters
│   ├── rules/                      # Vectorized YAML rule engine
│   ├── rag/                        # RAG pipeline (ChromaDB + Ollama)
│   ├── agents/                     # Multi-agent system + MessageBus
│   └── api/                        # FastAPI endpoints
├── scripts/
│   ├── run_pipeline.py             # Full pipeline orchestrator
│   ├── run_drift_report.py         # Drift + PSI analysis
│   ├── run_eda.py                  # Exploratory data analysis
│   ├── start_all.bat / .sh         # Launch all 3 services
├── notebooks/                      # 13 exploration notebooks
├── tests/                          # Test suite
├── data/                           # (gitignored) CSVs, parquet, cache
├── streamlit_app.py                # Interactive demo UI
├── docker-compose.yml              # Containerized deployment
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🎯 Design Patterns

| Pattern | Usage |
|---------|-------|
| **Strategy** | 5 anomaly detectors implementing `BaseDetector` interface |
| **Composite** | 6 context adjusters implementing `BaseAdjuster` |
| **Facade** | `AnomalyEngine`, `ContextEngine`, `RuleEngine` — hide subsystem complexity |
| **Observer / Pub-Sub** | `MessageBus` for inter-agent communication |
| **Dependency Injection** | `dependency_injector` Container — 7 providers, fail-soft |
| **Template Method** | `BaseAgent` defines `run()`, subclasses implement `_execute_impl()` |

---

## 🔬 MLOps

### MLflow Integration
- Experiment: `fraud_detection_supervized`
- Tracked: hyperparameters, AUC, AP, best_iteration
- Model registry: XGBoost with input signature
- All training runs browsable in `mlflow ui`

### Drift Monitoring
- **Engine:** Evidently 0.7+ if compatible, otherwise manual PSI (Python 3.12 compatibility fallback)
- **Threshold:** PSI > 0.2 = drift detected
- **Output:** `data/outputs/drift_report.html` + `data/outputs/drift_summary.json`

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **ML / Anomaly** | scikit-learn (IsolationForest), XGBoost, LightGBM, SHAP |
| **Data** | pandas, NumPy, PyArrow (Parquet) |
| **API** | FastAPI, Pydantic, Uvicorn |
| **RAG** | ChromaDB, sentence-transformers, Ollama |
| **Agents** | Custom async, ThreadPoolExecutor |
| **DI** | dependency-injector |
| **MLOps** | MLflow, Evidently (or manual PSI fallback) |
| **UI** | Streamlit, Plotly |
| **Logging** | loguru |

---

## 🐳 Docker

```bash
# Build and run
docker-compose up --build

# API: http://localhost:8000/docs
# Streamlit: http://localhost:8501
# MLflow: http://localhost:5000
```

Note: Ollama must be running on the host (or in a separate container) for RAG to work.

---

## 📚 Documentation

- **[TECHNICAL_DOC.md](TECHNICAL_DOC.md)** — Detailed architecture, decisions, trade-offs, performance analysis (Turkish)
- **[Notebooks](notebooks/)** — 13 exploration notebooks (data prep, SHAP, ROC/PR curves, RAG tests, agent tests, etc.)

---

## ⚠️ Known Limitations

- **RAG multilingual weakness:** Uses `all-MiniLM-L6-v2` (English-optimized). Turkish queries have lower retrieval quality. Multilingual embedding model recommended for production.
- **Agent OOM on full pipeline:** AnomalyAgent doesn't pass `sample_size` through. Fix is 2 lines but introduces regression risk; deferred.
- **Evidently 0.7 vs Python 3.12:** Pydantic-v1 incompatibility. Script auto-falls back to manual PSI.
- **API response time (<50ms) relies on pre-computed cache:** Real-time streaming would need different architecture (Kafka + online inference).

---

## 🤝 Contributing

This is a case study / reference architecture. Feel free to fork and adapt. For production use, see the limitations above and consider:
- Federated learning for multi-tenant data privacy
- Online learning for fast model updates
- GNN for organized fraud ring detection
- Streaming infrastructure (Kafka + Faust)

---

## 📜 License

[MIT](LICENSE) — see LICENSE file for details.

**Third-party data notice:** This project uses the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/c/ieee-fraud-detection) under the competition's terms of use. The dataset is NOT included in this repository.

---

## 🙏 Acknowledgments

- IEEE-CIS Fraud Detection dataset (Kaggle competition)
- scikit-learn, XGBoost, ChromaDB, Ollama, MLflow, FastAPI, Streamlit communities
- Local LLMs: gemma4:e2b, qwen2.5, gemma3

---

**Built with focus on production realism, explainability, and local-only execution.**

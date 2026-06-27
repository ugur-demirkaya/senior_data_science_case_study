#!/bin/bash
# Tum servisleri paralel baslatir (Bash / Git Bash)
# Kullanim: bash scripts/start_all.sh

cd "$(dirname "$0")/.."

echo ""
echo "========================================"
echo "  Fraud Detection - Tum Servisler"
echo "========================================"
echo ""

echo "[1/3] API baslatiliyor (port 8000)..."
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!
sleep 3

echo "[2/3] MLflow UI baslatiliyor (port 5000)..."
mlflow ui --host 127.0.0.1 --port 5000 &
MLFLOW_PID=$!
sleep 2

echo "[3/3] Streamlit baslatiliyor (port 8501)..."
streamlit run streamlit_app.py &
STREAMLIT_PID=$!

echo ""
echo "Tum servisler baslatildi!"
echo ""
echo "  - API Docs:    http://localhost:8000/docs"
echo "  - MLflow UI:   http://localhost:5000"
echo "  - Streamlit:   http://localhost:8501"
echo ""
echo "Kapatmak icin Ctrl+C basin..."

trap "kill $API_PID $MLFLOW_PID $STREAMLIT_PID 2>/dev/null" EXIT
wait

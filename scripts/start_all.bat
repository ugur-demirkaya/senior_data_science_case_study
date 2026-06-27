@echo off
REM Tum servisleri tek pencerede baslatir (Windows)
REM Kullanım: scripts\start_all.bat

setlocal

echo.
echo ========================================
echo  Fraud Detection - Tum Servisler
echo ========================================
echo.

cd /d "%~dp0\.."

echo [1/3] API baslatiliyor (port 8000)...
start "API" cmd /k "python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul

echo [2/3] MLflow UI baslatiliyor (port 5000)...
start "MLflow" cmd /k "mlflow ui --host 127.0.0.1 --port 5000"
timeout /t 2 /nobreak >nul

echo [3/3] Streamlit baslatiliyor (port 8501)...
start "Streamlit" cmd /k "streamlit run streamlit_app.py"

echo.
echo Tum servisler baslatildi!
echo.
echo  - API Docs:    http://localhost:8000/docs
echo  - MLflow UI:   http://localhost:5000
echo  - Streamlit:   http://localhost:8501
echo.
echo Kapatmak icin her pencerede Ctrl+C basin.
echo.
pause

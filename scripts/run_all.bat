@echo off
setlocal
echo ==========================================
echo Starting Offline RAG Assistant...
echo ==========================================

:: Ensure we are in the correct directory (project root)
cd /d "%~dp0\.."

:: 1. CHECK FOR PYTHON
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in your PATH.
    echo Please install Python from python.org before running.
    pause
    exit /b
)

:: 2. CHECK FOR VIRTUAL ENVIRONMENT
if not exist "rag_env\Scripts\activate.bat" (
    echo [ERROR] Virtual environment 'rag_env' NOT found in: %cd%
    echo ---------------------------------------------------
    echo Please follow these steps to set up this computer:
    echo 1. python -m venv rag_env
    echo 2. rag_env\Scripts\python.exe -m pip install -r requirements.txt
    echo ---------------------------------------------------
    pause
    exit /b
)

:: Activate the virtual environment
call rag_env\Scripts\activate.bat

:: Set strictly offline environment variables
set TRANSFORMERS_OFFLINE=1
set HF_HUB_OFFLINE=1

echo.
echo [1/2] Launching API Server...
:: Using cmd /k keeps the window open if the server crashes
start "API Server" cmd /k "python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8000"

echo [2/2] Waiting for API to warm up (5s)...
timeout /t 5 /nobreak > nul

echo [3/3] Launching Streamlit UI...
:: Using cmd /k keeps the window open if the UI crashes
start "Streamlit UI" cmd /k "streamlit run app/ui/streamlit_app.py --server.port 8501"

echo.
echo ✅ App running!
echo UI: http://localhost:8501
echo API Docs: http://localhost:8000/docs
echo.
echo (Keep this window open. Close it to stop the service.)
pause

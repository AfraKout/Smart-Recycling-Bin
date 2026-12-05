@echo off
REM Lance les 3 services + la page Streamlit sous Windows (une fenêtre par service).
setlocal
cd /d "%~dp0"
set "PYTHON_RUNNER=python"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "PYTHON_RUNNER=%VIRTUAL_ENV%\Scripts\python.exe"
if not defined VIRTUAL_ENV if exist ".venv\Scripts\python.exe" set "PYTHON_RUNNER=.venv\Scripts\python.exe"
if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=2"
if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=2"
start "material-service" "%PYTHON_RUNNER%" -m uvicorn app:app --app-dir services/material-service --host 127.0.0.1 --port 8001
start "recycle-service"  "%PYTHON_RUNNER%" -m uvicorn app:app --app-dir services/recycle-service  --host 127.0.0.1 --port 8002
start "bottle-service"   "%PYTHON_RUNNER%" -m uvicorn app:app --app-dir services/bottle-service   --host 127.0.0.1 --port 8003
"%PYTHON_RUNNER%" -m app.service_health || exit /b 1
"%PYTHON_RUNNER%" -m streamlit run app/streamlit_app.py --server.port 8501

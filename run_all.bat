@echo off
REM Lance les 3 services + la page Streamlit sous Windows (une fenêtre par service).
cd /d %~dp0
start "material-service" uvicorn app:app --app-dir services/material-service --port 8001
start "recycle-service"  uvicorn app:app --app-dir services/recycle-service  --port 8002
start "bottle-service"   uvicorn app:app --app-dir services/bottle-service   --port 8003
timeout /t 3 >nul
streamlit run app/streamlit_app.py --server.port 8501

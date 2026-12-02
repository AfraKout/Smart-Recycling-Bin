#!/usr/bin/env bash
# Lance les 3 services + la page Streamlit. Ctrl+C arrête tout.
# Usage : ./run_all.sh            (depuis la racine du dépôt)
set -e
cd "$(dirname "$0")"
trap 'echo; echo "Arrêt..."; kill 0' EXIT

uvicorn app:app --app-dir services/material-service --port 8001 &
uvicorn app:app --app-dir services/recycle-service  --port 8002 &
uvicorn app:app --app-dir services/bottle-service   --port 8003 &
sleep 2
streamlit run app/streamlit_app.py --server.port 8501

#!/usr/bin/env bash
# Lance les 3 services + la page Streamlit. Ctrl+C arrête tout.
# Usage : ./run_all.sh            (depuis la racine du dépôt)
set -e
cd "$(dirname "$0")"

python_runner=python
if [[ -z "${VIRTUAL_ENV:-}" && -x .venv/bin/python ]]; then
    python_runner=.venv/bin/python
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

pids=()
trap 'if ((${#pids[@]})); then kill "${pids[@]}" 2>/dev/null || true; fi' EXIT
"$python_runner" -m uvicorn app:app --app-dir services/material-service --host 127.0.0.1 --port 8001 &
pids+=("$!")
"$python_runner" -m uvicorn app:app --app-dir services/recycle-service --host 127.0.0.1 --port 8002 &
pids+=("$!")
"$python_runner" -m uvicorn app:app --app-dir services/bottle-service --host 127.0.0.1 --port 8003 &
pids+=("$!")
"$python_runner" -m app.service_health
"$python_runner" -m streamlit run app/streamlit_app.py --server.port 8501

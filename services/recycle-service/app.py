"""recycle-service (port 8002) — responsable : Adam.

Détecte chaque déchet : organique ou recyclable.
Lancer seul :  uvicorn app:app --app-dir services/recycle-service --port 8002
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # racine du dépôt, pour "import shared"

from shared.api import create_app  # noqa: E402

SERVICE_NAME = "recycle-service"
CLASSES = ["organique", "recyclable"]
MODEL_PATH = HERE / "model" / "model.pth"

app = create_app(SERVICE_NAME, CLASSES, MODEL_PATH)

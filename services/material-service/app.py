"""material-service (port 8001) — responsable : Afra.

Détecte chaque déchet et donne son matériau.
Lancer seul :  uvicorn app:app --app-dir services/material-service --port 8001
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # racine du dépôt, pour "import shared"

from shared.api import create_app  # noqa: E402

SERVICE_NAME = "material-service"
CLASSES = ["carton", "papier", "plastique", "metal", "verre"]
MODEL_PATH = HERE / "model" / "model.pth"

app = create_app(SERVICE_NAME, CLASSES, MODEL_PATH)

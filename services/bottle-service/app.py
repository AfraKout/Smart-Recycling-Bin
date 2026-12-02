"""bottle-service (port 8003) — responsable : Khaled.

Détecte canettes et bouteilles et donne leur type.
Lancer seul :  uvicorn app:app --app-dir services/bottle-service --port 8003
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # racine du dépôt, pour "import shared"

from shared.api import create_app  # noqa: E402

SERVICE_NAME = "bottle-service"
CLASSES = ["canette_alu", "bouteille_pet", "bouteille_verre", "bouteille_lait_hdpe"]
MODEL_PATH = HERE / "model" / "model.pth"

app = create_app(SERVICE_NAME, CLASSES, MODEL_PATH)

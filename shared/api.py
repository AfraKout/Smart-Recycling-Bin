"""Fabrique d'API FastAPI commune aux 3 microservices.

Chaque service appelle create_app(nom, classes, chemin_du_modele).
- Si model.pth existe : vraies prédictions Faster R-CNN.
- Sinon : réponses FICTIVES (mock) au même format, pour que la page Streamlit
  et les autres services avancent sans attendre l'entraînement.

Contrat (figé, voir README) :
    POST /predict  (multipart, champ "image")
    -> {"service": ..., "model": ..., "detections": [{"box": [x1,y1,x2,y2], "label": ..., "score": ...}], "temps_ms": ...}
    GET /health
    -> {"status": "ok", "service": ..., "mode": "model" | "mock", "classes": [...]}
"""
import hashlib
import io
import os
import random
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", 0.5))
NMS_IOU = float(os.environ.get("NMS_IOU", 0.5))


def mock_detections(image, classes, image_bytes, service_name):
    """Boîtes factices mais réalistes : 1 à 3 « déchets » par image.

    Les positions dépendent seulement de l'image : les 3 services « voient »
    les mêmes déchets (boîtes un peu décalées), mais chacun donne sa propre
    classe, et parfois en rate un. La même photo donne toujours la même
    réponse : pratique pour tester la fusion.
    """
    image_seed = int(hashlib.md5(image_bytes).hexdigest(), 16) % (2**32)
    where = random.Random(image_seed)  # positions communes aux 3 services
    what = random.Random(image_seed + sum(map(ord, service_name)))  # propre au service
    w, h = image.size
    detections = []
    for _ in range(where.randint(1, 3)):
        bw, bh = where.uniform(0.15, 0.35) * w, where.uniform(0.2, 0.5) * h
        x1, y1 = where.uniform(0, w - bw), where.uniform(0, h - bh)
        if what.random() < 0.2:
            continue  # ce service « rate » ce déchet
        dx, dy = what.uniform(-0.05, 0.05) * bw, what.uniform(-0.05, 0.05) * bh
        x1, y1 = max(0, x1 + dx), max(0, y1 + dy)
        detections.append(
            {
                "box": [round(x1), round(y1), round(min(w, x1 + bw)), round(min(h, y1 + bh))],
                "label": what.choice(classes),
                "score": round(what.uniform(0.5, 0.99), 3),
            }
        )
    return detections


def create_app(service_name, classes, model_path):
    app = FastAPI(title=service_name)
    state = {"model": None, "classes": list(classes), "device": "cpu"}

    model_path = Path(os.environ.get("MODEL_PATH", model_path))
    if model_path.exists():
        # Import ici : en mode mock, pas besoin de torch pour démarrer.
        import torch

        from shared.model import load_checkpoint

        state["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        state["model"], state["classes"] = load_checkpoint(model_path, state["device"])
        print(f"[{service_name}] modèle chargé : {model_path} (classes={state['classes']})")
    else:
        print(f"[{service_name}] pas de {model_path} -> mode MOCK (boîtes factices)")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "service": service_name,
            "mode": "model" if state["model"] is not None else "mock",
            "classes": state["classes"],
        }

    @app.post("/predict")
    async def predict_endpoint(image: UploadFile = File(...)):
        start = time.perf_counter()
        data = await image.read()
        try:
            pil = Image.open(io.BytesIO(data)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(status_code=400, detail="Fichier image illisible")

        if state["model"] is None:
            detections = mock_detections(pil, state["classes"], data, service_name)
            model_name = "mock"
        else:
            from shared.model import ARCH, predict

            detections = predict(
                state["model"], state["classes"], pil, CONF_THRESHOLD, NMS_IOU, state["device"]
            )
            model_name = ARCH

        return {
            "service": service_name,
            "model": model_name,
            "detections": detections,
            "temps_ms": round((time.perf_counter() - start) * 1000),
        }

    return app

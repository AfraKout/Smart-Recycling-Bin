"""Client HTTP partagé par les deux chemins d'inférence."""

import io
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import requests

RECYCLE = "recycle-service"
MATERIAL = "material-service"
BOTTLE = "bottle-service"
SERVICES = {
    MATERIAL: os.environ.get("MATERIAL_URL", "http://127.0.0.1:8001"),
    RECYCLE: os.environ.get("RECYCLE_URL", "http://127.0.0.1:8002"),
    BOTTLE: os.environ.get("BOTTLE_URL", "http://127.0.0.1:8003"),
}
TIMEOUT_S = float(os.environ.get("PREDICT_TIMEOUT_S", "30"))
CONNECT_TIMEOUT_S = 2


@dataclass(frozen=True)
class ServiceCall:
    service: str
    response: dict | None = None
    error: str | None = None

    @property
    def status(self):
        if self.response is None:
            return "unavailable"
        return "mock" if self.response["model"] == "mock" else "real"


def encode_image(image):
    with io.BytesIO() as buffer:
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(buffer, format="JPEG", quality=95)
        return buffer.getvalue()


def call_service(name, url, image_bytes):
    try:
        response = requests.post(
            f"{url.rstrip('/')}/predict",
            files={"image": ("photo.jpg", image_bytes, "image/jpeg")},
            timeout=(min(CONNECT_TIMEOUT_S, TIMEOUT_S), TIMEOUT_S),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        return ServiceCall(name, error=str(error))
    if (
        not isinstance(payload, dict)
        or payload.get("service") != name
        or not isinstance(payload.get("model"), str)
        or not payload["model"]
        or not isinstance(payload.get("detections"), list)
    ):
        return ServiceCall(name, error="Réponse incompatible avec le contrat /predict.")
    return ServiceCall(name, payload)


def call_parallel(services, image_bytes, predict):
    with ThreadPoolExecutor(max_workers=len(services)) as pool:
        return list(pool.map(lambda name: predict(name, image_bytes), services))


def predict_service(name, image_bytes):
    return call_service(name, SERVICES[name], image_bytes)


def check_health(name, url):
    response = requests.get(f"{url.rstrip('/')}/health", timeout=2)
    response.raise_for_status()
    payload = response.json()
    if (
        not isinstance(payload, dict)
        or payload.get("service") != name
        or payload.get("status") != "ok"
        or payload.get("mode") not in ("model", "mock")
    ):
        raise ValueError("Réponse /health incompatible avec le service attendu.")
    return payload["mode"]

"""Chaque service testé seul, en mode mock (sans model.pth)."""
import importlib.util
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SERVICES = ["material-service", "recycle-service", "bottle-service"]


def load_app(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "services" / name / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (120, 160, 200)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("name", SERVICES)
def test_health(name):
    client = TestClient(load_app(name).app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["service"] == name


@pytest.mark.parametrize("name", SERVICES)
def test_predict_respecte_le_contrat(name):
    module = load_app(name)
    client = TestClient(module.app)
    r = client.post("/predict", files={"image": ("x.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"service", "model", "detections", "temps_ms"}
    assert body["service"] == name
    for det in body["detections"]:
        x1, y1, x2, y2 = det["box"]
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480
        assert det["label"] in module.CLASSES
        assert 0 <= det["score"] <= 1


def test_image_illisible():
    client = TestClient(load_app("bottle-service").app)
    r = client.post("/predict", files={"image": ("x.jpg", b"pas une image", "image/jpeg")})
    assert r.status_code == 400

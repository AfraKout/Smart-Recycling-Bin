import pytest
import requests

from app import service_health
from app.inference import MATERIAL, RECYCLE, check_health


def test_startup_reports_missing_service_after_other_service_is_ready(monkeypatch, capsys):
    def health(name, url):
        if name == MATERIAL:
            raise requests.ConnectionError("connection refused")
        return "model"

    monkeypatch.setattr(service_health, "check_health", health)
    urls = {RECYCLE: "http://127.0.0.1:8002", MATERIAL: "http://127.0.0.1:8001"}
    assert not service_health.wait_for_services(urls, timeout=0)
    output = capsys.readouterr().out
    assert "recycle-service (http://127.0.0.1:8002) — modèle chargé" in output
    assert "material-service indisponible sur http://127.0.0.1:8001 — connection refused" in output


def test_health_rejects_unexpected_service_on_port(monkeypatch):
    result = requests.Response()
    result.status_code = 200
    result._content = b'{"service":"recycle-service","status":"ok","mode":"model"}'
    monkeypatch.setattr(requests, "get", lambda url, timeout: result)
    with pytest.raises(ValueError, match="service attendu"):
        check_health(MATERIAL, "http://127.0.0.1:8001")

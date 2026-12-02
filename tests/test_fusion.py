import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from fusion import fuse, iou, which_bin  # noqa: E402


def resp(service, *dets):
    return {"service": service, "model": "mock", "temps_ms": 1,
            "detections": [{"box": b, "label": l, "score": s} for b, l, s in dets]}


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_arbre_bac():
    assert which_bin("organique") == "marron"
    assert which_bin("verre") == "vert"
    assert which_bin("bouteille_verre") == "vert"
    assert which_bin("bouteille_pet") == "jaune"
    assert which_bin("carton") == "jaune"
    assert which_bin("recyclable") == "jaune"


def test_bouteille_gagne_sur_materiau():
    objs = fuse([
        resp("material-service", ([100, 100, 200, 300], "plastique", 0.95)),
        resp("recycle-service", ([102, 98, 201, 305], "recyclable", 0.9)),
        resp("bottle-service", ([101, 101, 199, 299], "bouteille_verre", 0.7)),
    ])
    assert len(objs) == 1
    assert objs[0]["label"] == "bouteille_verre" and objs[0]["bin"] == "vert"
    assert set(objs[0]["votes"]) == {"material-service", "recycle-service", "bottle-service"}


def test_organique_seul_va_au_marron():
    objs = fuse([resp("recycle-service", ([0, 0, 50, 50], "organique", 0.8))])
    assert objs[0]["bin"] == "marron"


def test_deux_dechets_separes():
    objs = fuse([
        resp("material-service", ([0, 0, 50, 50], "carton", 0.9)),
        resp("recycle-service", ([300, 300, 400, 400], "organique", 0.9)),
    ])
    assert sorted(o["bin"] for o in objs) == ["jaune", "marron"]


def test_service_en_panne():
    assert fuse([]) == []


def test_real_model_wins_over_mock():
    real = resp(
        "recycle-service",
        ([0, 0, 100, 100], "organique", 0.8),
    )
    real["model"] = "fasterrcnn_mobilenet_v3"

    mock = resp(
        "bottle-service",
        ([0, 0, 100, 100], "bouteille_verre", 0.99),
        ([200, 200, 300, 300], "bouteille_pet", 0.95),
    )

    objs = fuse([real, mock])

    assert len(objs) == 1
    assert objs[0]["label"] == "organique"
    assert objs[0]["bin"] == "marron"
    assert objs[0]["decided_by"] == "recycle-service"


def test_real_model_without_detections_ignores_mock():
    real = resp("recycle-service")
    real["model"] = "fasterrcnn_mobilenet_v3"

    mock = resp(
        "bottle-service",
        ([0, 0, 100, 100], "bouteille_verre", 0.99),
    )

    assert fuse([real, mock]) == []


def test_all_real_models_keep_specialization_priority():
    material = resp(
        "material-service",
        ([0, 0, 100, 100], "plastique", 0.95),
    )

    bottle = resp(
        "bottle-service",
        ([0, 0, 100, 100], "bouteille_verre", 0.7),
    )

    material["model"] = "fasterrcnn_mobilenet_v3"
    bottle["model"] = "fasterrcnn_mobilenet_v3"

    objs = fuse([material, bottle])

    assert len(objs) == 1
    assert objs[0]["bin"] == "vert"
    assert objs[0]["decided_by"] == "bottle-service"

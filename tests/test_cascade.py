import io
from dataclasses import replace
from threading import Barrier

import pytest
import requests
from PIL import Image

from app.cascade import CascadeConfig, analyze_cascade, analyze_classic, crop_bounds
from app.inference import BOTTLE, CONNECT_TIMEOUT_S, MATERIAL, RECYCLE, TIMEOUT_S, ServiceCall, call_service

FULL = (100, 100)
TARGET = (20, 20, 60, 60)
CROP = (48, 48)
LOCAL_TARGET = (4, 4, 44, 44)


def detection(label, score=0.95, box=LOCAL_TARGET):
    return {"box": box, "label": label, "score": score}


def response(service, *predictions, model="fasterrcnn_mobilenet_v3"):
    return ServiceCall(service, {"service": service, "model": model, "detections": list(predictions)})


class Detectors:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, service, payload):
        with Image.open(io.BytesIO(payload)) as sent:
            key = (service, sent.size)
            self.calls.append(key)
        return self.answers[key]


@pytest.fixture
def image():
    return Image.new("RGB", FULL, "#805030")


def run(image, category, stages, **kwargs):
    detectors = Detectors({(RECYCLE, FULL): response(RECYCLE, category), **stages})
    analysis = analyze_cascade(image, predict=detectors, **kwargs)
    assert len(analysis.calls) == len(detectors.calls)
    return analysis.objects[0], detectors.calls


def test_organic_terminates_after_first_stage(image):
    obj, calls = run(image, detection("organique", box=TARGET), {})
    assert calls == [(RECYCLE, FULL)]
    assert (obj.label, obj.bin, obj.status) == ("organique", "marron", "confirmed")
    assert obj.stages[MATERIAL].status == obj.stages[BOTTLE].status == "skipped"


@pytest.mark.parametrize("material", ["carton", "papier"])
def test_paper_and_cardboard_terminate_after_material(image, material):
    obj, calls = run(image, detection("recyclable", box=TARGET),
                     {(MATERIAL, CROP): response(MATERIAL, detection(material))})
    assert calls == [(RECYCLE, FULL), (MATERIAL, CROP)]
    assert (obj.label, obj.bin, obj.status) == (material, "jaune", "confirmed")
    assert obj.stages[MATERIAL].prediction.box == TARGET
    assert obj.stages[BOTTLE].status == "skipped"


@pytest.mark.parametrize(("material", "subtype", "bin_id"), [
    ("plastique", "bouteille_pet", "jaune"),
    ("plastique", "bouteille_lait_hdpe", "jaune"),
    ("metal", "canette_alu", "jaune"),
    ("verre", "bouteille_verre", "vert"),
])
def test_compatible_bottle_refines_material(image, material, subtype, bin_id):
    obj, calls = run(image, detection("recyclable", box=TARGET), {
        (MATERIAL, CROP): response(MATERIAL, detection(material)),
        (BOTTLE, CROP): response(BOTTLE, detection(subtype)),
    })
    assert calls == [(RECYCLE, FULL), (MATERIAL, CROP), (BOTTLE, CROP)]
    assert (obj.label, obj.bin, obj.status) == (subtype, bin_id, "confirmed")


def test_plastic_bag_keeps_material_when_no_container_found(image):
    obj, calls = run(image, detection("recyclable", box=TARGET), {
        (MATERIAL, CROP): response(MATERIAL, detection("plastique")),
        (BOTTLE, CROP): response(BOTTLE),
    })
    assert calls[-1] == (BOTTLE, CROP)
    assert obj.stages[BOTTLE].status == "missing"
    assert (obj.label, obj.bin, obj.status) == ("plastique", "jaune", "confirmed")


def test_incompatible_bottle_is_recorded_and_material_retained(image):
    obj, _ = run(image, detection("recyclable", box=TARGET), {
        (MATERIAL, CROP): response(MATERIAL, detection("plastique")),
        (BOTTLE, CROP): response(BOTTLE, detection("bouteille_verre")),
    })
    assert (obj.label, obj.bin, obj.status) == ("plastique", "jaune", "fallback")
    assert obj.stages[BOTTLE].status == "conflict"
    assert obj.stages[BOTTLE].prediction.label == "bouteille_verre"
    assert obj.stages[BOTTLE].rejections[-1].reason == "material_conflict"
    assert obj.score == obj.stages[MATERIAL].prediction.score


def test_crop_trace_records_geometry_score_and_ranking_rejections(image):
    obj, _ = run(image, detection("recyclable", box=TARGET), {
        (MATERIAL, CROP): response(
            MATERIAL,
            detection("papier", .82),
            detection("carton", .93, (7, 7, 41, 41)),
            detection("verre", .59, (5, 5, 43, 43)),
            detection("metal", .98, (17, 17, 30, 30)),
            detection("plastique", .99, (44, 0, 48, 4)),
        ),
    })
    assert obj.label == "papier" and obj.score == .82
    rejected = {item.prediction.label: item for item in obj.stages[MATERIAL].rejections}
    assert {label: item.reason for label, item in rejected.items()} == {
        "carton": "lower_rank",
        "verre": "score_below_threshold",
        "metal": "target_iou_below_threshold",
        "plastique": "center_outside_target",
    }
    assert rejected["metal"].prediction.box == (33, 33, 46, 46)


def test_crops_from_original_include_padding_and_clip_at_image_boundary(image):
    assert crop_bounds((2, 4, 42, 54), FULL, .1) == (0, 0, 46, 59)
    assert crop_bounds((93, 85, 100, 100), FULL, .1) == (92, 83, 100, 100)
    assert crop_bounds(TARGET, FULL, .08) == (16, 16, 64, 64)
    image.paste("#ff0000", TARGET)

    def predict(service, payload):
        with Image.open(io.BytesIO(payload)) as sent:
            if service == RECYCLE:
                assert sent.size == FULL
                return response(RECYCLE, detection("recyclable", box=TARGET))
            assert sent.size == CROP
            assert sent.getpixel((24, 24))[0] > 245
            assert sent.getpixel((24, 24))[1] < 10
        return response(MATERIAL, detection("papier"))

    obj = analyze_cascade(image, predict=predict).objects[0]
    assert (obj.box, obj.crop_box) == (TARGET, (16, 16, 64, 64))
    assert image.getpixel((0, 0)) == (128, 80, 48)


def test_neighbor_inside_crop_is_rejected_even_with_higher_score(image):
    # Both boxes lie in the crop and its rival has enough IoU with the target.
    config = replace(CascadeConfig(), crop_margin=.25)
    neighbor = (37, 20, 77, 60)
    detectors = Detectors({
        (RECYCLE, FULL): response(RECYCLE, detection("recyclable", box=TARGET),
                                  detection("organique", box=neighbor)),
        (MATERIAL, (60, 60)): response(MATERIAL,
                                      detection("verre", .999, (27, 10, 60, 50)),
                                      detection("papier", .75, (10, 10, 50, 50))),
    })
    analysis = analyze_cascade(image, predict=detectors, config=config)
    assert [obj.label for obj in analysis.objects] == ["papier", "organique"]
    assert len(analysis.calls) == 2
    detectors.answers[(MATERIAL, (60, 60))] = response(
        MATERIAL, detection("verre", .999, (27, 10, 60, 50))
    )
    analysis = analyze_cascade(image, predict=detectors, config=config)
    assert analysis.objects[0].label == "recyclable"
    assert analysis.objects[0].stages[MATERIAL].status == "missing"


@pytest.mark.parametrize("initial", [response(RECYCLE), ServiceCall(RECYCLE, error="timeout")])
def test_empty_or_unavailable_first_stage_recovers_only_in_assisted_mode(image, initial):
    detectors = Detectors({
        (RECYCLE, FULL): initial,
        (MATERIAL, FULL): response(MATERIAL, detection("carton", box=TARGET)),
        (BOTTLE, FULL): response(BOTTLE),
        (MATERIAL, CROP): response(MATERIAL, detection("carton")),
    })
    strict = analyze_cascade(image, predict=detectors)
    assert strict.objects == [] and detectors.calls == [(RECYCLE, FULL)]
    assisted = analyze_cascade(image, predict=detectors, localization="on_empty")
    obj, = assisted.objects
    assert len(assisted.calls) == 4
    assert (obj.label, obj.status) == ("carton", "fallback")
    assert set(obj.provenance) == {MATERIAL}


def test_low_organic_is_verified_by_material(image):
    obj, calls = run(image, detection("organique", .63, TARGET), {
        (RECYCLE, CROP): response(RECYCLE, detection("organique", .58)),
        (MATERIAL, CROP): response(MATERIAL, detection("papier", .84)),
    })
    assert calls == [(RECYCLE, FULL), (RECYCLE, CROP), (MATERIAL, CROP)]
    assert obj.stages["recheck"].status == "low"
    assert (obj.label, obj.status) == ("papier", "fallback")


def test_low_scores_produce_uncertainty_without_a_bin(image):
    obj, _ = run(image, detection("recyclable", .55, TARGET), {
        (MATERIAL, CROP): response(MATERIAL, detection("verre", .59)),
    }, config=replace(CascadeConfig(), recheck_category=False))
    assert obj.stages["recheck"].status == "skipped"
    assert obj.stages[MATERIAL].status == "low"
    assert (obj.label, obj.bin, obj.status) == (None, None, "uncertain")


def test_organic_crop_and_confident_material_conflict_leaves_uncertain(image):
    obj, _ = run(image, detection("organique", .55, TARGET), {
        (RECYCLE, CROP): response(RECYCLE, detection("organique", .94)),
        (MATERIAL, CROP): response(MATERIAL, detection("plastique", .89)),
    })
    assert obj.stages[BOTTLE].status == "skipped"
    assert (obj.label, obj.bin, obj.status) == (None, None, "uncertain")


@pytest.mark.parametrize("service", [MATERIAL, BOTTLE])
def test_service_failure_preserves_partial_decision(image, service):
    stages = {
        (MATERIAL, CROP): response(MATERIAL, detection("verre")),
        (BOTTLE, CROP): response(BOTTLE),
    }
    stages[service, CROP] = ServiceCall(service, error="timeout")
    obj, calls = run(image, detection("recyclable", box=TARGET), stages)
    assert calls == [(RECYCLE, FULL), (MATERIAL, CROP), (BOTTLE, CROP)]
    assert obj.stages[service].status == "unavailable"
    assert (obj.label, obj.bin, obj.status) == (
        ("recyclable", None, "uncertain") if service == MATERIAL
        else ("verre", "vert", "fallback")
    )


@pytest.mark.parametrize("score", [.84, .90])
def test_container_can_recover_during_material_outage_only_above_stricter_cutoff(image, score):
    obj, _ = run(image, detection("recyclable", box=TARGET), {
        (MATERIAL, CROP): ServiceCall(MATERIAL, error="connection refused"),
        (BOTTLE, CROP): response(BOTTLE, detection("bouteille_verre", score)),
    })
    assert (obj.label, obj.bin, obj.status) == ("recyclable", None, "uncertain")
    stage = obj.stages[BOTTLE]
    assert stage.status == ("low" if score < CascadeConfig().bottle_fallback_score else "provisional")
    assert stage.prediction.label == "bouteille_verre"


def test_material_outage_does_not_route_unreliable_category_to_bottle(image):
    obj, calls = run(image, detection("organique", .52, TARGET), {
        (RECYCLE, CROP): response(RECYCLE),
        (MATERIAL, CROP): ServiceCall(MATERIAL, error="timeout"),
    })
    assert calls == [(RECYCLE, FULL), (RECYCLE, CROP), (MATERIAL, CROP)]
    assert obj.stages[BOTTLE].status == "blocked"
    assert (obj.label, obj.bin, obj.status) == (None, None, "uncertain")


def test_assisted_merges_very_close_proposals_but_keeps_overlapping_objects(image):
    neighbor = (25, 20, 65, 60)  # IoU .78, distinct center
    detectors = Detectors({
        (RECYCLE, FULL): response(RECYCLE, detection("organique", box=TARGET),
                                  detection("organique", box=neighbor)),
        (MATERIAL, FULL): response(MATERIAL, detection("papier", box=(21, 20, 60, 60))),
        (BOTTLE, FULL): response(BOTTLE, detection("bouteille_pet", box=TARGET)),
    })
    analysis = analyze_cascade(image, predict=detectors, localization="assisted")
    assert [(obj.id, obj.box) for obj in analysis.objects] == [(1, TARGET), (2, neighbor)]
    assert set(analysis.objects[0].provenance) == {RECYCLE, MATERIAL, BOTTLE}
    assert set(analysis.objects[1].provenance) == {RECYCLE}
    assert [obj.label for obj in analysis.objects] == ["organique", "organique"]
    assert len(analysis.calls) == 3


def test_objects_can_run_concurrently_with_stable_ids(image):
    start_material = Barrier(2)
    near, far = (10, 10, 30, 30), (55, 55, 75, 75)

    def predict(service, payload):
        if service == RECYCLE:
            return response(RECYCLE, detection("recyclable", box=far),
                            detection("recyclable", box=near))
        assert service == MATERIAL
        start_material.wait(timeout=3)
        return response(MATERIAL, detection("papier", box=(2, 2, 22, 22)))

    result = analyze_cascade(image, config=replace(CascadeConfig(), workers=2), predict=predict)
    assert [(obj.id, obj.box, obj.label) for obj in result.objects] == [
        (1, near, "papier"), (2, far, "papier"),
    ]


def test_mock_cannot_localize_after_empty_recycle_or_affect_crop(image):
    detectors = Detectors({
        (RECYCLE, FULL): response(RECYCLE, detection("organique", box=TARGET), model="mock"),
        (MATERIAL, FULL): response(MATERIAL, detection("plastique", box=TARGET)),
        (BOTTLE, FULL): response(BOTTLE, detection("bouteille_verre", box=(65, 65, 95, 95)),
                                 model="mock"),
        (MATERIAL, CROP): response(MATERIAL, detection("plastique")),
        (BOTTLE, CROP): response(BOTTLE, detection("bouteille_pet"), model="mock"),
    })
    analysis = analyze_cascade(image, predict=detectors, localization="assisted")
    obj, = analysis.objects
    assert len(analysis.calls) == 5
    assert obj.label == "plastique" and set(obj.provenance) == {MATERIAL}
    assert obj.stages[RECYCLE].status == obj.stages[BOTTLE].status == "mock"


def test_classic_keeps_priority_and_demo_separate(image):
    detectors = Detectors({
        (RECYCLE, FULL): response(RECYCLE, detection("organique", box=TARGET), model="mock"),
        (MATERIAL, FULL): response(MATERIAL, detection("plastique", box=TARGET)),
        (BOTTLE, FULL): response(BOTTLE, detection("bouteille_verre", box=TARGET)),
    })
    analysis = analyze_classic(image, predict=detectors)
    obj, = analysis.objects
    assert not analysis.demo and len(analysis.calls) == 3
    assert (obj.label, obj.bin, obj.status) == ("bouteille_verre", "vert", "classic")
    assert obj.stages[RECYCLE].prediction is None
    for key, answer in detectors.answers.items():
        detectors.answers[key] = response(answer.service, *answer.response["detections"], model="mock")
    demo = analyze_classic(image, predict=detectors)
    assert demo.demo and len(demo.calls) == 3
    assert demo.objects[0].status == "demo"


def test_http_client_handles_timeouts_with_existing_api_contract(monkeypatch):
    def post(url, *, files, timeout):
        assert url == "http://service/predict"
        assert files == {"image": ("photo.jpg", b"jpeg", "image/jpeg")}
        assert timeout == (min(CONNECT_TIMEOUT_S, TIMEOUT_S), TIMEOUT_S)
        raise requests.Timeout("timeout")

    monkeypatch.setattr(requests, "post", post)
    call = call_service(MATERIAL, "http://service/", b"jpeg")
    assert call.status == "unavailable" and call.error == "timeout"

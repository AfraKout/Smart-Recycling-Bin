from app.cascade import Prediction, Proposal, Stage
from app.inference import RECYCLE
from training.oracle_crops import Target, localize, read_targets, score_stage, summarize, suppress_parts


def recycled(box, label="recyclable"):
    pred = Prediction(box, label, .95)
    return Proposal(pred, {RECYCLE: pred})


def test_parts_require_containment_and_a_corroborated_parent():
    parent = recycled((20, 10, 80, 170))
    part = recycled((30, 12, 68, 52))
    separate = recycled((75, 25, 115, 95))
    organic_inside = recycled((55, 110, 75, 145), "organique")
    proposals = [part, separate, parent, organic_inside]
    bottle = Prediction(parent.anchor.box, "bouteille_pet", .90)
    kept, rejected = suppress_parts(proposals, [bottle])
    assert kept == [separate, parent, organic_inside]
    assert rejected[0].prediction == part.anchor and rejected[0].reference == parent.anchor.box
    assert suppress_parts(proposals, [Prediction(bottle.box, "bouteille_pet", .84)])[0] == proposals


def test_localization_distinguishes_contained_parts_and_misses():
    fruit = Target(1, "apple", (0, 0, 80, 100), "organique", None, "none")
    bag = Target(2, "bag", (120, 20, 250, 160), "recyclable", "plastique", "none")
    full = Prediction(fruit.box, "recyclable", .98)
    part = Prediction((30, 40, 60, 80), "organique", .95)
    pairs, stats = localize([full, part], [fruit, bag])
    assert pairs == {1: full}
    assert stats["missed"] == [2]
    assert stats["extras"][0]["reason"] == "contained_part_or_partial"
    assert score_stage(Stage("accepted", "", full), fruit, "organique")["outcome"] == "wrong_class"
    assert score_stage(Stage("accepted", "", part), fruit, "organique")["outcome"] == "prediction_off_target"


def test_visual_class_override_uses_the_original_annotation_rectangle(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text("1 .5 .5 .5 .5\n", encoding="utf-8")
    spec = {"complete": True, "objects": {"1": {"class": "metal", "container": "canette_alu", "name": "can"}}}
    targets = read_targets(path, (100, 200), spec, ["BIODEGRADABLE", "PLASTIC"], {"PLASTIC": "plastique"})
    assert targets == [Target(1, "can", (25, 50, 75, 150), "recyclable", "metal", "canette_alu")]


def test_suppressed_proposal_stays_in_paired_denominator():
    images = {"partial.jpg": {"complete": False, "targets": [{
        "truth": {"category": "recyclable", "material": "metal", "container": "canette_alu"},
        "baseline_matched": True,
        "inputs": {"auto_parts_8": None},
    }]}}
    summary = summarize(images)
    assert summary["localization_complete_images"] == {}
    assert summary["missing_inputs"]["auto_parts_8"] == 1
    paired = summary["classification_on_baseline_matched_targets"]["auto_parts_8"]
    assert all(counts == {"input_unavailable": 1} for counts in paired.values())

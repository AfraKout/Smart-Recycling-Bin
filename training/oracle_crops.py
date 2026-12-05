"""Diagnostic sur des annotations revues du split valid, avec les checkpoints locaux."""

import argparse
import ast
import io
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from PIL import Image

from app.cascade import (
    BOTTLE_MATERIAL, LABELS, Box, CascadeConfig, ObjectResult, Rejection, add_proposals,
    clip_box, crop_bounds, detections, evaluate_crop_call, route_object,
)
from app.fusion import iou
from app.inference import BOTTLE, MATERIAL, RECYCLE, ServiceCall, encode_image
from training.compare_pipelines import match_objects

ROOT = Path(__file__).resolve().parents[1]
NAMES = (RECYCLE, MATERIAL, BOTTLE)
MATCH_IOU = 0.50
HIGH_PET_SCORE = 0.90
PADDING = {"auto_0": 0.0, "auto_8": 0.08, "auto_20": 0.20, "auto_parts_8": 0.08}


@dataclass(frozen=True)
class Target:
    index: int
    name: str
    box: Box
    category: str
    material: str | None
    container: str | None


def service_classes(service_file):
    tree = ast.parse(service_file.read_text(encoding="utf-8"))
    assignment = next(
        node for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CLASSES" for target in node.targets)
    )
    return ast.literal_eval(assignment.value)


def load_detectors(device):
    from shared.model import load_checkpoint

    models, mappings = {}, {}
    for name in NAMES:
        model_path = ROOT / "services" / name / "model/model.pth"
        service_file = ROOT / "services" / name / "app.py"
        config_file = ROOT / "training/configs" / f"{name.removesuffix('-service')}.json"
        configured = json.loads(config_file.read_text(encoding="utf-8"))["classes"]
        declared = service_classes(service_file)
        model, classes = load_checkpoint(model_path, device)
        if classes != configured or classes != declared or set(classes) != LABELS[name]:
            raise ValueError(f"{name}: checkpoint {classes}, service {declared}, configuration {configured}")
        outputs = model.roi_heads.box_predictor.cls_score.out_features
        if outputs != len(classes) + 1:
            raise ValueError(f"{name}: expected {len(classes) + 1} classifier outputs, got {outputs}")
        with model_path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        mappings[name] = {"checkpoint_sha256": digest, "checkpoint": classes,
                          "service": declared, "training_config": configured,
                          "indices": dict(enumerate(["background", *classes]))}
        models[name] = (model, classes)
    return models, mappings


def read_targets(path, size, spec, source_classes, material_map):
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reviewed = {int(index): info for index, info in spec["objects"].items()}
    if spec["complete"] and set(reviewed) != set(range(1, len(lines) + 1)):
        raise ValueError(f"{path.name}: complete review must cover every annotation")
    targets = []
    width, height = size
    for index, info in sorted(reviewed.items()):
        if not 1 <= index <= len(lines):
            raise ValueError(f"{path.name}: unknown annotation {index}")
        raw_class, cx, cy, w, h = map(float, lines[index - 1].split())
        if (not all(math.isfinite(v) for v in (raw_class, cx, cy, w, h))
                or int(raw_class) != raw_class or not 0 <= raw_class < len(source_classes) or min(w, h) <= 0):
            raise ValueError(f"{path.name}: invalid annotation {index}")
        source = source_classes[int(raw_class)]
        label = info.get("class", "organique" if source == "BIODEGRADABLE" else material_map[source])
        container = info["container"]
        if label not in LABELS[MATERIAL] | {"organique"} or container not in LABELS[BOTTLE] | {None, "none"}:
            raise ValueError(f"{path.name}: incompatible class or container for annotation {index}")
        if container in BOTTLE_MATERIAL and BOTTLE_MATERIAL[container] != label:
            raise ValueError(f"{path.name}: inconsistent container/material on annotation {index}")
        xmin, ymin, xmax, ymax = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if min(xmin, ymin) < -1e-6 or max(xmax, ymax) > 1 + 1e-6:
            raise ValueError(f"{path.name}: annotation {index} extends outside the image")
        box = clip_box((xmin * width, ymin * height, xmax * width, ymax * height), size)
        if box is None:
            raise ValueError(f"{path.name}: empty annotation {index}")
        category = "organique" if label == "organique" else "recyclable"
        targets.append(Target(index, info["name"], box, category, None if label == "organique" else label, container))
    return targets


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def coverage(box, region):
    width = max(0, min(box[2], region[2]) - max(box[0], region[0]))
    height = max(0, min(box[3], region[3]) - max(box[1], region[1]))
    return width * height / area(box)


def suppress_parts(proposals, containers):
    """Hypothèse évaluée uniquement ici. Exige un parent corroboré par un détecteur indépendant."""
    bottles = [p for p in containers if p.label != "canette_alu" and p.score >= 0.85]
    retained, rejected = [], []
    for candidate in sorted(proposals, key=lambda item: -area(item.anchor.box)):
        part = candidate.anchor
        parent = next((
            item.anchor for item in retained
            if part.label == item.anchor.label == "recyclable"
            and area(part.box) <= 0.5 * area(item.anchor.box)
            and coverage(part.box, item.anchor.box) >= 0.90
            and any(iou(item.anchor.box, bottle.box) >= 0.60
                    and coverage(part.box, bottle.box) >= 0.90 for bottle in bottles)
        ), None)
        if parent is None:
            retained.append(candidate)
        else:
            rejected.append(Rejection(part, "contained_part_with_bottle_support", reference=parent.box))
    kept_ids = {id(item) for item in retained}
    return [item for item in proposals if id(item) in kept_ids], rejected


def localize(predictions, targets):
    pairs = dict((index, pred) for pred, index in
                 match_objects(predictions, [(x.box, x.index) for x in targets], MATCH_IOU))
    matched = {id(p) for p in pairs.values()}
    extras = []
    for pred in predictions:
        if id(pred) in matched:
            continue
        duplicate = next((t for t in targets if iou(pred.box, t.box) >= MATCH_IOU), None)
        part = next((t for t in targets if area(pred.box) < 0.70 * area(t.box)
                     and coverage(pred.box, t.box) >= 0.85), None)
        reason = "duplicate" if duplicate else "contained_part_or_partial" if part else "unmatched"
        reference = duplicate or part
        extras.append({"prediction": asdict(pred), "reason": reason, "target_index": reference.index if reference else None})
    return pairs, {"proposals": len(predictions), "matched": len(pairs),
                   "missed": [t.index for t in targets if t.index not in pairs], "extras": extras}


def service_threshold(service, label, config):
    if service == RECYCLE:
        return config.organic_score if label == "organique" else config.recyclable_score
    return config.material_score if service == MATERIAL else config.bottle_score


def score_stage(stage, target, expected):
    prediction = stage.prediction if stage.status == "accepted" else None
    overlap = iou(prediction.box, target.box) if prediction else None
    if expected is None:
        outcome = "unscored"
    elif prediction is None:
        outcome = "correct" if expected == "none" else "no_accepted_prediction"
    elif overlap < MATCH_IOU:
        outcome = "prediction_off_target"
    elif prediction.label == expected:
        outcome = "correct"
    else:
        outcome = "wrong_class"
    return {"expected": expected, "outcome": outcome, "prediction_iou": overlap}


def grade_input(mode, image, target, anchor, neighbors, reviewed_neighbors, padding, config, predict, full_calls):
    frame = (0, 0, *image.size)
    crop = frame if mode == "full" else crop_bounds(anchor, image.size, padding)
    payload = None if mode == "full" else encode_image(image.crop(crop))
    expected = {RECYCLE: target.category, MATERIAL: target.material, BOTTLE: target.container}
    results = {}
    for name in NAMES:
        call = full_calls[name] if mode == "full" else predict(name, payload)
        stage = evaluate_crop_call(call, crop, anchor, neighbors, config,
                                   lambda label: service_threshold(name, label, config))
        grade = score_stage(stage, target, expected[name])
        grade.update({
            "status": stage.status,
            "reason": stage.reason,
            "prediction": asdict(stage.prediction) if stage.prediction else None,
            "rejections": [asdict(item) for item in stage.rejections],
        })
        if name == BOTTLE:
            grade["high_pet_raw"] = [
                raw for raw in call.response["detections"]
                if raw["label"] == "bouteille_pet" and raw["score"] >= HIGH_PET_SCORE
            ]
            x, y, _, _ = crop
            grade["high_pet_raw_iou"] = [
                iou((l + x, t + y, r + x, b + y), target.box)
                for l, t, r, b in (raw["box"] for raw in grade["high_pet_raw"])
            ]
            grade["high_pet_accepted"] = (
                stage.status == "accepted" and stage.prediction.label == "bouteille_pet"
                and stage.prediction.score >= HIGH_PET_SCORE
            )
        results[name] = grade
    return {
        "crop": crop,
        "target_coverage": coverage(target.box, crop),
        "visible_neighbors": [other.index for other in reviewed_neighbors if coverage(other.box, crop) >= 0.10],
        "services": results,
    }


def diagnose(image, targets, config, predict):
    payload = encode_image(image)
    full_calls = {name: predict(name, payload) for name in NAMES}
    full_detections = {name: detections(call, image.size) for name, call in full_calls.items()}
    box_rejections, initial = [], []
    add_proposals(initial, full_calls[RECYCLE], image.size, config, rejections=box_rejections)
    parts, part_rejections = suppress_parts(initial, full_detections[BOTTLE])
    sources = {"baseline": initial, "bottle_parts": parts}
    pairs, localization = {}, {}
    for name, proposals in sources.items():
        pairs[name], localization[name] = localize([p.anchor for p in proposals], targets)
    for name, preds in full_detections.items():
        _, localization[name] = localize(preds, targets)
    data = {"localization": localization, "duplicate_rejections": [asdict(r) for r in box_rejections],
            "part_rejections": [asdict(r) for r in part_rejections], "targets": []}
    data["part_rejections_matched_baseline"] = [
        index for index, pred in pairs["baseline"].items()
        if any(r.prediction is pred for r in part_rejections)
    ]
    for target in targets:
        reviewed_neighbors = [other for other in targets if other.index != target.index]
        ground_neighbors = [other.box for other in reviewed_neighbors]
        modes = {
            mode: grade_input(mode, image, target, target.box, ground_neighbors, reviewed_neighbors,
                              0.08, config, predict, full_calls)
            for mode in ("full", "oracle_8")
        }
        row = {"truth": asdict(target), "baseline_matched": target.index in pairs["baseline"], "inputs": modes}
        for mode, margin in PADDING.items():
            profile = "bottle_parts" if mode == "auto_parts_8" else "baseline"
            anchor = pairs[profile].get(target.index)
            if anchor is None:
                modes[mode] = None
                continue
            proposals = sources[profile]
            neighbors = [p.anchor.box for p in proposals if p.anchor is not anchor]
            modes[mode] = grade_input(mode, image, target, anchor.box, neighbors, reviewed_neighbors,
                                      margin, config, predict, full_calls)
            if mode == "auto_8":
                proposal = next(p for p in proposals if p.anchor is anchor)
                obj = ObjectResult(target.index, anchor.box, crop_bounds(anchor.box, image.size, margin),
                                   proposal.provenance)
                route_object(obj, image, proposal, full_calls[RECYCLE], neighbors, config, predict)
                row["cascade"] = {
                    "label": obj.label, "bin": obj.bin, "score": obj.score, "status": obj.status,
                    "stages": {k: {"status": stage.status, "reason": stage.reason,
                                   "prediction": asdict(stage.prediction) if stage.prediction else None,
                                   "rejections": [asdict(rejection) for rejection in stage.rejections]}
                               for k, stage in obj.stages.items()},
                }
        data["targets"].append(row)
    return data


def summarize(images):
    localization, paired, all_targets, pet, context, rejections, missed_inputs = ({}, {}, {}, {}, {}, {}, Counter())
    for data in images.values():
        if data["complete"]:
            for profile, loc in data["localization"].items():
                counts = localization.setdefault(profile, Counter())
                counts.update(proposals=loc["proposals"], matched=loc["matched"], missed=len(loc["missed"]),
                              false_positives=len(loc["extras"]))
                counts.update(extra["reason"] for extra in loc["extras"])
        for row in data["targets"]:
            for mode, result in row["inputs"].items():
                if result is None:
                    missed_inputs[mode] += 1
                    truth = row["truth"]
                    for service, expected in zip(NAMES, (truth["category"], truth["material"], truth["container"])):
                        if expected not in (None, "none"):
                            all_targets.setdefault(mode, {}).setdefault(service, Counter())["input_unavailable"] += 1
                            if row["baseline_matched"]:
                                paired.setdefault(mode, {}).setdefault(service, Counter())["input_unavailable"] += 1
                    continue
                crops = context.setdefault(mode, Counter())
                crops.update(inputs=1, includes_neighbor=bool(result["visible_neighbors"]),
                             clips_target=bool(result["target_coverage"] < 0.95))
                for service, grade in result["services"].items():
                    # Subtype accuracy uses known positives. Non-bottles are tracked separately.
                    if grade["expected"] not in (None, "none"):
                        all_targets.setdefault(mode, {}).setdefault(service, Counter())[grade["outcome"]] += 1
                        if row["baseline_matched"]:
                            paired.setdefault(mode, {}).setdefault(service, Counter())[grade["outcome"]] += 1
                    if service == BOTTLE and grade["expected"] == "none":
                        counts = pet.setdefault(mode, Counter())
                        counts.update(non_bottles=1, any_high_pet=bool(grade["high_pet_raw"]),
                                      raw_high_pet_on_target=any(overlap >= MATCH_IOU
                                                                 for overlap in grade["high_pet_raw_iou"]),
                                      accepted_high_pet=bool(grade["high_pet_accepted"]),
                                      accepted_high_pet_on_target=bool(grade["high_pet_accepted"]
                                                                       and grade["prediction_iou"] >= MATCH_IOU))
                    rejections.setdefault(mode, {}).setdefault(service, Counter()).update(
                        rejected["reason"] for rejected in grade["rejections"]
                    )
    return {"localization_complete_images": localization, "classification_on_reviewed_targets": all_targets,
            "classification_on_baseline_matched_targets": paired, "missing_inputs": missed_inputs,
            "high_pet_on_reviewed_non_bottles": pet, "crop_context": context, "rejection_reasons": rejections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/household_benchmark")
    parser.add_argument("--manifest", type=Path, default=ROOT / "training/configs/oracle_reviewed_valid.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["split"] != "valid" or not manifest["images"] or args.threads < 1:
        parser.error("Use a non-empty review of the validation split and a positive thread count.")
    import torch
    from shared.model import ARCH, predict as model_predict

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    models, mappings = load_detectors(args.device)
    print("Checkpoint mappings verified.", flush=True)

    @lru_cache(maxsize=256)
    def predict(service, payload):
        model, classes = models[service]
        with Image.open(io.BytesIO(payload)) as image:
            preds = model_predict(model, classes, image, conf_threshold=0.50, nms_iou=0.50, device=args.device)
        return ServiceCall(service, {"service": service, "model": ARCH, "detections": preds})

    config = CascadeConfig()
    class_config = json.loads((ROOT / "training/configs/material.json").read_text(encoding="utf-8"))
    images = {}
    for filename, spec in manifest["images"].items():
        if Path(filename).name != filename:
            parser.error("Review entries must be image filenames inside valid/images.")
        path = args.data / "valid" / "images" / filename
        with Image.open(path) as source:
            image = source.convert("RGB")
        labels = args.data / "valid" / "labels" / f"{path.stem}.txt"
        targets = read_targets(labels, image.size, spec, class_config["source_classes"], class_config["remap"])
        images[filename] = {**diagnose(image, targets, config, predict),
                            "complete": spec["complete"], "note": spec.get("note")}
        predict.cache_clear()
        print(f"{len(images)}/{len(manifest['images'])}  {filename} ({len(targets)} targets)", flush=True)
    report = {"split": "valid", "checkpoints": mappings, "config": asdict(config), "padding_profiles": PADDING,
              "service_postprocess": {"score_threshold": 0.50, "nms_iou": 0.50},
              "matching_iou": MATCH_IOU, "high_pet_score": HIGH_PET_SCORE, "images": images,
              "summary": summarize(images)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()

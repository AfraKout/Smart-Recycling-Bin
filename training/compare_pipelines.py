"""Compare les pipelines sur les mêmes photos annotées via les API réelles."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.cascade import BOTTLE_MATERIAL, CascadeConfig, analyze_cascade, analyze_classic
from app.fusion import iou, which_bin
from app.inference import SERVICES, encode_image, predict_service
from training.dataset import TrashDetectionDataset, load_config

MODES = ("classic", "strict", "assisted")


def match_objects(objects, truth, threshold):
    """Appariement glouton, par IoU décroissant, indépendant des classes."""
    overlaps = sorted(
        ((iou(obj.box, box), p, t) for p, obj in enumerate(objects)
         for t, (box, _) in enumerate(truth)),
        key=lambda pair: (-pair[0], pair[1], pair[2]),
    )
    used_predictions, used_truth = set(), set()
    for overlap, p, t in overlaps:
        if overlap < threshold:
            break
        if p not in used_predictions and t not in used_truth:
            used_predictions.add(p)
            used_truth.add(t)
            yield objects[p], truth[t][1]


def coarse(label):
    if label is None or label == "organique":
        return label
    return "recyclable"


def image_counts(analysis, truth, threshold):
    counts = Counter(annotations=len(truth), predictions=len(analysis.objects))
    counts["bins_annotated"] = sum(label != "recyclable" for _, label in truth)
    counts["materials_annotated"] = sum(label not in {"recyclable", "organique"} for _, label in truth)
    for obj, label in match_objects(analysis.objects, truth, threshold):
        counts["matched"] += 1
        counts["coarse_correct"] += coarse(obj.label) == coarse(label)
        if label != "recyclable":
            counts["bins_matched"] += 1
            counts["bins_correct"] += obj.bin == which_bin(label)
        if label not in {"organique", "recyclable"}:
            counts["materials_matched"] += 1
            counts["materials_correct"] += BOTTLE_MATERIAL.get(obj.label, obj.label) == label
    counts["false_positives"] = counts["predictions"] - counts["matched"]
    counts["missed"] = counts["annotations"] - counts["matched"]
    counts["uncertain"] = sum(obj.status == "uncertain" for obj in analysis.objects)
    counts["fallback"] = sum(obj.status == "fallback" for obj in analysis.objects)
    return counts


def rate(counts, numerator, denominator):
    return round(counts[numerator] / counts[denominator], 4) if counts[denominator] else None


def summarize(counts, times, calls):
    return {
        **counts,
        "recall": rate(counts, "matched", "annotations"),
        "coarse_accuracy_matched": rate(counts, "coarse_correct", "matched"),
        "coarse_accuracy_all": rate(counts, "coarse_correct", "annotations"),
        "material_accuracy_matched": rate(counts, "materials_correct", "materials_matched"),
        "material_accuracy_all": rate(counts, "materials_correct", "materials_annotated"),
        "bin_accuracy_matched": rate(counts, "bins_correct", "bins_matched"),
        "bin_accuracy_all": rate(counts, "bins_correct", "bins_annotated"),
        "service_calls": sum(calls),
        "service_calls_per_image": round(mean(calls), 2),
        "mean_latency_ms": round(mean(times), 1),
        "median_latency_ms": round(median(times), 1),
    }


def evaluate(dataset, paths, config, match_threshold):
    totals = {mode: Counter() for mode in MODES}
    times = {mode: [] for mode in MODES}
    calls = {mode: [] for mode in MODES}
    for index, path in enumerate(paths):
        with Image.open(path) as source:
            image = source.convert("RGB")
        boxes, labels = dataset.read_boxes(path, *image.size)
        truth = list(zip(boxes, (dataset.classes[label - 1] for label in labels)))
        offset = index % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            if mode == "classic":
                result = analyze_classic(image)
            else:
                result = analyze_cascade(image, localization=mode, config=config)
            failures = [call for call in result.calls if call.status != "real"]
            if failures:
                call = failures[0]
                raise RuntimeError(f"{path.name}, {mode}: {call.service} ({call.status}) {call.error or ''}")
            totals[mode].update(image_counts(result, truth, match_threshold))
            times[mode].append(result.elapsed_ms)
            calls[mode].append(len(result.calls))
        print(f"{index + 1}/{len(paths)} {path.name}", file=sys.stderr, flush=True)
    return {mode: summarize(totals[mode], times[mode], calls[mode]) for mode in MODES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--annotations", choices=("household", "coarse"), default="household",
                        help="household : classes BIODEGRADABLE à PLASTIC de l’annotateur ; "
                             "coarse : mêmes indices, ramenés à organique/recyclable")
    parser.add_argument("--config", type=Path, help="Seuils de cascade en JSON (ou CASCADE_CONFIG)")
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--limit", type=int, help="Limiter aux N premières photos annotées")
    parser.add_argument("--output", type=Path, help="Enregistrer les résultats en JSON")
    args = parser.parse_args()
    if not 0 < args.match_iou <= 1 or (args.limit is not None and args.limit < 1):
        parser.error("Vérifier --match-iou et --limit.")
    config = CascadeConfig.load(args.config)
    source = load_config(ROOT / "training/configs/recycle.json")
    if args.annotations == "household":
        material = load_config(ROOT / "training/configs/material.json")
        source["classes"] = ["organique", *material["classes"]]
        source["remap"] = {**material["remap"], "BIODEGRADABLE": "organique"}
    dataset = TrashDetectionDataset(args.data, args.split, source, train=False)
    labeled = [path for path in dataset.images if (dataset.lbl_dir / f"{path.stem}.txt").is_file()]
    if not labeled:
        parser.error("Aucune photo avec un fichier d’annotation dans ce split.")
    paths = labeled[:args.limit]
    warmup = encode_image(Image.new("RGB", (640, 480)))
    for name, url in SERVICES.items():
        response = requests.get(f"{url}/health", timeout=5)
        response.raise_for_status()
        if response.json()["mode"] != "model" or predict_service(name, warmup).status != "real":
            raise RuntimeError(f"{name} doit utiliser un checkpoint réel.")
    metrics = evaluate(dataset, paths, config, args.match_iou)
    report = {
        "split": args.split,
        "annotations": args.annotations,
        "images": len(paths),
        "image_files": [path.name for path in paths],
        "unannotated_images_skipped": len(dataset.images) - len(labeled),
        "matching_iou": args.match_iou,
        "cascade_config": vars(config),
        "modes": metrics,
    }
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Évaluation d'un détecteur : mAP@0.5, mAP@0.5:0.95 et précision par classe (torchmetrics).

Exemples :
    # mAP sur le split de test
    python training/evaluate.py --model model.pth --config training/configs/bottle.json \
        --data data/drinking_waste --split test

    # Prédictions dessinées sur NOS 10 photos (dossier d'images, sans annotations)
    python training/evaluate.py --model model.pth --photos mes_photos/ --out-dir resultats/
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import ImageDraw, Image
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du dépôt
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import IMAGE_EXTS, TrashDetectionDataset, collate_fn, load_config  # noqa: E402
from shared.model import load_checkpoint, predict  # noqa: E402


@torch.no_grad()
def evaluate(model, loader, device, classes):
    """Renvoie un dict de métriques. On garde TOUTES les boîtes du modèle
    (pas de seuil 0,5 ici) : c'est la façon standard de calculer le mAP."""
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        preds = [{k: v.cpu() for k, v in o.items()} for o in outputs]
        gts = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metric.update(preds, gts)
    res = metric.compute()

    results = {
        "mAP@0.5": round(res["map_50"].item(), 4),
        "mAP@0.5:0.95": round(res["map"].item(), 4),
        "par_classe_mAP@0.5:0.95": {},
    }
    # map_per_class est dans l'ordre de res["classes"] (indices 1..N présents dans le jeu)
    class_ids = res["classes"].reshape(-1).tolist()
    per_class = res["map_per_class"].reshape(-1).tolist()
    for cid, value in zip(class_ids, per_class):
        results["par_classe_mAP@0.5:0.95"][classes[int(cid) - 1]] = round(value, 4)
    return results


def draw_predictions(model, classes, photos_dir, out_dir, device, conf):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(photos_dir).iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        image = Image.open(path).convert("RGB")
        dets = predict(model, classes, image, conf_threshold=conf, device=device)
        d = ImageDraw.Draw(image)
        for det in dets:
            d.rectangle(det["box"], outline="red", width=max(2, image.width // 200))
            d.text((det["box"][0] + 3, det["box"][1] + 3), f"{det['label']} {det['score']:.2f}", fill="red")
        image.save(out_dir / path.name)
        print(f"{path.name}: {len(dets)} boîte(s) {[(x['label'], x['score']) for x in dets[:5]]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="model.pth")
    p.add_argument("--config", help="training/configs/xxx.json (pour le mAP)")
    p.add_argument("--data", help="dossier du dataset (pour le mAP)")
    p.add_argument("--split", default="test")
    p.add_argument("--photos", help="dossier de photos à annoter")
    p.add_argument("--out-dir", default="resultats")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_checkpoint(args.model, device)

    if args.data:
        cfg = load_config(args.config)
        ds = TrashDetectionDataset(args.data, args.split, cfg, train=False)
        loader = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_fn)
        results = evaluate(model, loader, device, classes)
        print(json.dumps(results, indent=2, ensure_ascii=False))

    if args.photos:
        draw_predictions(model, classes, args.photos, args.out_dir, device, args.conf)


if __name__ == "__main__":
    main()

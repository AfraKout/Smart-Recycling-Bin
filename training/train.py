"""Boucle d'entraînement Faster R-CNN écrite par nous (pas de YOLO, pas de Trainer).

Exemple (Colab, GPU) :
    python training/train.py --config training/configs/bottle.json \
        --data data/drinking_waste --epochs 12 \
        --out-dir /content/drive/MyDrive/smart-bin/bottle

À chaque époque :
- last.pth  : modèle + optimiseur (pour reprendre si Colab se déconnecte : --resume)
- model.pth : meilleur modèle (mAP@0.5 sur valid) -> à copier dans services/<service>/model/
- history.json : perte et mAP de chaque époque (pour le rapport)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du dépôt
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import TrashDetectionDataset, collate_fn, load_config  # noqa: E402
from evaluate import evaluate  # noqa: E402
from shared.model import build_model, save_checkpoint  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="training/configs/xxx.json")
    p.add_argument("--data", required=True, help="dossier contenant train/ et valid/")
    p.add_argument("--val-split", default="valid", help="'valid' (Roboflow) ou 'val'")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out-dir", default="runs/exp")
    p.add_argument("--resume", help="last.pth pour reprendre un entraînement coupé")
    p.add_argument("--max-images", type=int, help="limiter le nb d'images (test rapide)")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. Données
    cfg = load_config(args.config)
    classes = cfg["classes"]
    train_ds = TrashDetectionDataset(args.data, "train", cfg, train=True)
    val_ds = TrashDetectionDataset(args.data, args.val_split, cfg, train=False)
    if args.max_images:
        train_ds = Subset(train_ds, range(min(args.max_images, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.max_images, len(val_ds))))
    print(f"Images : {len(train_ds)} train, {len(val_ds)} validation, classes = {classes}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, collate_fn=collate_fn)

    # ---- 2. Modèle : poids COCO + nouvelle tête à len(classes) + 1 sorties
    model = build_model(len(classes), pretrained=True).to(device)

    # ---- 3. Optimiseur SGD + baisse du lr à 70 % des époques
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[max(1, int(0.7 * args.epochs))], gamma=0.1
    )

    start_epoch, best_map, history = 0, -1.0, []
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_map, history = ckpt["epoch"] + 1, ckpt["best_map"], ckpt["history"]
        print(f"Reprise à l'époque {start_epoch + 1}")

    for epoch in range(start_epoch, args.epochs):
        # ---- 4. Une époque d'entraînement
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for i, (images, targets) in enumerate(train_loader):
            images = [img.to(device) for img in images]
            targets = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)}
                       for t in targets]

            # Échauffement : lr qui monte doucement pendant les 200 premières itérations
            if epoch == 0 and i < 200:
                for g in optimizer.param_groups:
                    g["lr"] = args.lr * (i + 1) / 200

            # En mode train, le modèle renvoie directement ses pertes
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            if not math.isfinite(loss.item()):
                print(f"  perte infinie à l'itér {i} : lot ignoré")
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)  # évite les explosions
            optimizer.step()

            total += loss.item(); n += 1
            if i % 50 == 0:
                print(f"  époque {epoch + 1} itér {i}/{len(train_loader)} perte {loss.item():.3f}")
        scheduler.step()

        # ---- 5. Évaluation sur la validation
        metrics = evaluate(model, val_loader, device, classes)
        history.append({"epoch": epoch + 1, "loss": round(total / max(n, 1), 4), **metrics})
        print(f"Époque {epoch + 1}/{args.epochs} - perte {total / max(n, 1):.3f} - "
              f"mAP@0.5 {metrics['mAP@0.5']:.3f} - mAP@0.5:0.95 {metrics['mAP@0.5:0.95']:.3f} "
              f"({time.time() - t0:.0f}s)")

        # ---- 6. Sauvegardes (à chaque époque : Colab peut couper à tout moment)
        if metrics["mAP@0.5"] > best_map:
            best_map = metrics["mAP@0.5"]
            save_checkpoint(model, classes, out / "model.pth", epoch + 1, metrics)
            print(f"  -> nouveau meilleur modèle sauvegardé : {out / 'model.pth'}")
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "best_map": best_map,
                    "history": history}, out / "last.pth")
        (out / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False))

    print(f"Terminé. Meilleur mAP@0.5 = {best_map:.3f}. Modèle : {out / 'model.pth'}")


if __name__ == "__main__":
    main()

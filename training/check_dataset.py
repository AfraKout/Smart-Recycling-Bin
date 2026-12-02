"""Vérifie un dataset AVANT d'entraîner (jour 1 du planning).

    python training/check_dataset.py --config training/configs/recycle.json --data data/garbage3
    python training/check_dataset.py ... --show 5     # dessine 5 images annotées dans check/

Affiche, pour chaque split : nb d'images, nb d'images sans boîte, nb de boîtes par
classe du dataset (avant remap) et par NOTRE classe (après remap).
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import TrashDetectionDataset, load_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--show", type=int, default=0, help="nb d'images à dessiner dans check/")
    args = p.parse_args()
    cfg = load_config(args.config)

    for split in ["train", "valid", "val", "test"]:
        if not (Path(args.data) / split / "images").exists():
            continue
        ds = TrashDetectionDataset(args.data, split, cfg)
        raw, ours, empty = Counter(), Counter(), 0
        for img in ds.images:
            txt = ds.lbl_dir / (img.stem + ".txt")
            lines = txt.read_text().splitlines() if txt.exists() else []
            for line in lines:
                if len(line.split()) == 5:
                    idx = int(float(line.split()[0]))
                    name = cfg["source_classes"][idx] if idx < len(cfg["source_classes"]) else f"INCONNU_{idx}"
                    raw[name] += 1
                    dst = cfg["remap"].get(name)
                    ours[dst or "(ignorée)"] += 1
            if not lines:
                empty += 1
        print(f"\n== {split} : {len(ds)} images, {empty} sans boîte")
        print("  classes du dataset :", dict(raw))
        print("  nos classes        :", dict(ours))

        if args.show and split == "train":
            out = Path("check"); out.mkdir(exist_ok=True)
            for i in random.sample(range(len(ds)), min(args.show, len(ds))):
                img = Image.open(ds.images[i]).convert("RGB")
                boxes, labels = ds.read_boxes(ds.images[i], *img.size)
                d = ImageDraw.Draw(img)
                for b, l in zip(boxes, labels):
                    d.rectangle(b, outline="lime", width=3)
                    d.text((b[0] + 3, b[1] + 3), cfg["classes"][l - 1], fill="lime")
                img.save(out / ds.images[i].name)
            print(f"  {args.show} images annotées dessinées dans check/ : vérifier à l'oeil !")


if __name__ == "__main__":
    main()

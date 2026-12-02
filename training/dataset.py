"""Classe Dataset PyTorch commune aux 3 détecteurs.

Format attendu (celui des exports « YOLO » de Roboflow/Kaggle) :

    data/<mon_dataset>/
        train/images/xxx.jpg     train/labels/xxx.txt
        valid/images/...         valid/labels/...
        test/images/...          test/labels/...      (optionnel)

Chaque ligne d'un .txt :  <indice_classe> <cx> <cy> <w> <h>
(centre, largeur, hauteur, normalisés entre 0 et 1).

On convertit en boîtes (x1, y1, x2, y2) en pixels, et on applique le
« remap » de la config : classe du dataset -> notre classe (ou null = ignorée).
"""
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import hflip, to_tensor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    # Vérifications simples pour éviter les fautes de frappe dans le JSON.
    for src, dst in cfg["remap"].items():
        assert src in cfg["source_classes"], f"remap: '{src}' absent de source_classes"
        assert dst is None or dst in cfg["classes"], f"remap: '{dst}' absent de classes"
    return cfg


class TrashDetectionDataset(Dataset):
    def __init__(self, root, split, config, train=False, min_box_size=2):
        self.img_dir = Path(root) / split / "images"
        self.lbl_dir = Path(root) / split / "labels"
        self.train = train
        self.min_box_size = min_box_size
        self.classes = config["classes"]

        # indice dans le dataset -> indice dans NOS classes (1..N, 0 = fond), ou None
        self.index_map = {}
        for i, src_name in enumerate(config["source_classes"]):
            dst = config["remap"].get(src_name)
            self.index_map[i] = None if dst is None else self.classes.index(dst) + 1

        self.images = sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not self.images:
            raise FileNotFoundError(f"Aucune image dans {self.img_dir}")

        # Augmentation : luminosité (le flip est fait à la main car il bouge les boîtes).
        self.color = ColorJitter(brightness=0.3, contrast=0.2)

    def __len__(self):
        return len(self.images)

    def read_boxes(self, img_path, width, height):
        boxes, labels = [], []
        txt = self.lbl_dir / (img_path.stem + ".txt")
        if not txt.exists():
            return boxes, labels  # image sans objet : autorisé
        for line in txt.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue  # ligne vide ou polygone de segmentation : ignorée
            cls = int(float(parts[0]))
            label = self.index_map.get(cls)
            if label is None:
                continue  # classe retirée (ex. BIODEGRADABLE pour le détecteur matériau)
            cx, cy, w, h = (float(v) for v in parts[1:])
            x1 = max(0.0, (cx - w / 2) * width)
            y1 = max(0.0, (cy - h / 2) * height)
            x2 = min(float(width), (cx + w / 2) * width)
            y2 = min(float(height), (cy + h / 2) * height)
            if x2 - x1 < self.min_box_size or y2 - y1 < self.min_box_size:
                continue  # boîte trop petite = annotation cassée
            boxes.append([x1, y1, x2, y2])
            labels.append(label)
        return boxes, labels

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        boxes, labels = self.read_boxes(img_path, w, h)

        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.int64)

        if self.train:
            image = self.color(image)
            if random.random() < 0.5:
                image = hflip(image)
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        target = {"boxes": boxes, "labels": labels, "image_id": idx}
        return to_tensor(image), target


def collate_fn(batch):
    """Les images n'ont pas toutes la même taille : on renvoie des listes."""
    return tuple(zip(*batch))

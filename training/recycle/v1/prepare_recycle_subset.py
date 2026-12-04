from pathlib import Path
from collections import defaultdict
import random
import shutil

SOURCE = Path("data/garbage3")
DEST = Path("data/garbage3_subset")

SEED = 42
rng = random.Random(SEED)

LIMITS = {
    "train": 1500,
    "valid": 400,
    "test": None,
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def select_images(images, labels_dir, limit):
    if limit is None or len(images) <= limit:
        return images

    groups = defaultdict(list)

    for image in images:
        label_file = labels_dir / f"{image.stem}.txt"

        classes = tuple(sorted({
            int(line.split()[0])
            for line in label_file.read_text().splitlines()
            if len(line.split()) == 5
        }))

        groups[classes].append(image)

    quotas = {
        key: len(group) * limit / len(images)
        for key, group in groups.items()
    }

    counts = {
        key: int(quota)
        for key, quota in quotas.items()
    }

    remaining = limit - sum(counts.values())

    ranked = sorted(
        groups,
        key=lambda key: quotas[key] - counts[key],
        reverse=True,
    )

    for key in ranked[:remaining]:
        counts[key] += 1

    selected = []

    for key, group in groups.items():
        selected.extend(rng.sample(group, counts[key]))

    return selected


if DEST.exists():
    raise SystemExit(
        f"{DEST} already exists. "
        "Rename or remove the generated subset before rerunning."
    )

for split, limit in LIMITS.items():
    images_dir = SOURCE / split / "images"
    labels_dir = SOURCE / split / "labels"

    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    selected = select_images(images, labels_dir, limit)

    out_images = DEST / split / "images"
    out_labels = DEST / split / "labels"

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    for image in selected:
        shutil.copy2(image, out_images / image.name)

        label = labels_dir / f"{image.stem}.txt"
        shutil.copy2(label, out_labels / label.name)

    print(f"{split}: {len(images)} -> {len(selected)} images")

for filename in [
    "data.yaml",
    "README.dataset.txt",
    "README.roboflow.txt",
]:
    source_file = SOURCE / filename
    if source_file.exists():
        shutil.copy2(source_file, DEST / filename)

print("\nDataset prepared successfully!")
print(f"Location: {DEST}")
print(f"Random seed: {SEED}")

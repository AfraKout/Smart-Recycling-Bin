from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw
import math
import random
import shutil

FULL = Path("data/garbage3")
V1 = Path("data/garbage3_subset")
DEST = Path("data/garbage3_v2")
REVIEW = Path("check/v2_audit")

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

rng = random.Random(42)


def read_annotations(path):
    annotations = []

    for line in path.read_text().splitlines():
        if not line.strip():
            continue

        values = tuple(map(float, line.split()))

        if len(values) != 5:
            raise ValueError("Invalid annotation format")

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Non-finite annotation")

        cls, cx, cy, w, h = values

        if (
            not cls.is_integer()
            or not 0 <= cls < 6
            or not 0 <= cx <= 1
            or not 0 <= cy <= 1
            or not 0 < w <= 1
            or not 0 < h <= 1
        ):
            raise ValueError("Invalid annotation values")

        annotations.append(
            (int(cls), cx, cy, w, h)
        )

    return annotations


if DEST.exists():
    raise SystemExit(
        f"{DEST} already exists. "
        "Do not overwrite an existing experiment."
    )

out_images = DEST / "train/images"
out_labels = DEST / "train/labels"

out_images.mkdir(parents=True)
out_labels.mkdir(parents=True)
REVIEW.mkdir(parents=True, exist_ok=True)

counts = Counter()
composition = Counter()
rejected = []
records = []

images = sorted(
    p for p in (FULL / "train/images").iterdir()
    if p.suffix.lower() in EXTENSIONS
)

for image in images:
    label = FULL / "train/labels" / f"{image.stem}.txt"

    try:
        annotations = read_annotations(label)

    except (ValueError, OSError) as exc:
        rejected.append((image.name, str(exc)))
        continue

    shutil.copy2(image, out_images / image.name)
    shutil.copy2(label, out_labels / label.name)

    classes = {a[0] for a in annotations}

    organic = 0 in classes
    recyclable = any(c != 0 for c in classes)

    if organic and recyclable:
        category = "mixed"
    elif organic:
        category = "organic_only"
    elif recyclable:
        category = "recyclable_only"
    else:
        category = "empty"

    composition[category] += 1

    for cls, *_ in annotations:
        counts[
            "organique" if cls == 0 else "recyclable"
        ] += 1

    records.append({
        "image": image,
        "annotations": annotations,
        "category": category,
    })

# Preserve the exact V1 evaluation splits.
for split in ["valid", "test"]:
    shutil.copytree(V1 / split, DEST / split)

# Preserve dataset attribution and metadata.
for name in [
    "data.yaml",
    "README.dataset.txt",
    "README.roboflow.txt",
]:
    source = FULL / name
    if source.exists():
        shutil.copy2(source, DEST / name)


def draw_sample(record, destination):
    image = Image.open(record["image"]).convert("RGB")
    image.thumbnail((600, 600))

    width, height = image.size
    draw = ImageDraw.Draw(image)

    for cls, cx, cy, w, h in record["annotations"]:

        box = [
            max(0, (cx - w / 2) * width),
            max(0, (cy - h / 2) * height),
            min(width, (cx + w / 2) * width),
            min(height, (cy + h / 2) * height),
        ]

        color = "lime" if cls == 0 else "red"
        draw.rectangle(box, outline=color, width=2)

    image.save(destination)


# Inspect the most densely annotated examples.
dense = sorted(
    records,
    key=lambda r: len(r["annotations"]),
    reverse=True
)[:8]

# Inspect simpler organic objects.
simple_organic = [
    r for r in records
    if r["category"] == "organic_only"
    and 1 <= len(r["annotations"]) <= 3
]

# Inspect mixed organic/recyclable examples.
mixed = [
    r for r in records
    if r["category"] == "mixed"
]

groups = {
    "dense": dense,
    "simple_organic": rng.sample(
        simple_organic,
        min(8, len(simple_organic))
    ),
    "mixed": rng.sample(
        mixed,
        min(8, len(mixed))
    ),
}

for group, samples in groups.items():
    folder = REVIEW / group
    folder.mkdir(exist_ok=True)

    for i, record in enumerate(samples, start=1):
        draw_sample(
            record,
            folder / f"{i:02d}.jpg"
        )

print("\n===== V2 DATASET SUMMARY =====")
print("Original training images:", len(images))
print("Accepted training images:", len(records))
print("Rejected training images:", len(rejected))

print("\nImage composition:")
for category, count in composition.items():
    print(f"  {category}: {count}")

print("\nBounding boxes:")
for category, count in counts.items():
    print(f"  {category}: {count}")

print("\nSimple organic images:", len(simple_organic))
print("Mixed images:", len(mixed))

print("\nRejected files:")
for name, reason in rejected:
    print(f"  {name}: {reason}")

print("\nDataset location:", DEST)
print("Visual review location:", REVIEW)
print("V2 dataset prepared successfully!")

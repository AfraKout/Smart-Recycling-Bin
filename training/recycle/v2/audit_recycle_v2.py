from pathlib import Path
from collections import Counter
from statistics import median
import hashlib
import math

CLASSES = [
    "BIODEGRADABLE",
    "CARDBOARD",
    "GLASS",
    "METAL",
    "PAPER",
    "PLASTIC",
]

FULL = Path("data/garbage3")
SUBSET = Path("data/garbage3_subset")

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

SPLITS = {
    "train": FULL / "train",
    "valid": SUBSET / "valid",
    "test": SUBSET / "test",
}

hashes = {}
source_names = {}


def audit_split(split, root):
    images = sorted(
        p for p in (root / "images").iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    labels_dir = root / "labels"

    box_counts = Counter()
    image_counts = Counter()
    image_types = Counter()

    boxes_per_image = []

    missing_labels = 0
    invalid_annotations = 0
    duplicate_annotations = 0
    large_boxes = 0

    hashes[split] = set()
    source_names[split] = set()

    for image in images:

        # Detect identical image files.
        digest = hashlib.sha256(
            image.read_bytes()
        ).hexdigest()

        hashes[split].add(digest)

        # Identify possible Roboflow variants
        # of the same original image.
        source = image.stem.split(".rf.", 1)[0]
        source_names[split].add(source.lower())

        label_file = labels_dir / f"{image.stem}.txt"

        if not label_file.exists():
            missing_labels += 1
            continue

        seen_boxes = set()
        present_classes = set()
        valid_boxes = 0

        for line in label_file.read_text().splitlines():

            if not line.strip():
                continue

            try:
                values = tuple(map(float, line.split()))

                if len(values) != 5:
                    raise ValueError()

                if not all(math.isfinite(v) for v in values):
                    raise ValueError()

                cls, cx, cy, w, h = values

                if (
                    not cls.is_integer()
                    or not 0 <= cls < len(CLASSES)
                    or not 0 <= cx <= 1
                    or not 0 <= cy <= 1
                    or not 0 < w <= 1
                    or not 0 < h <= 1
                ):
                    raise ValueError()

            except ValueError:
                invalid_annotations += 1
                continue

            if values in seen_boxes:
                duplicate_annotations += 1

            seen_boxes.add(values)

            cls = int(cls)

            box_counts[CLASSES[cls]] += 1
            present_classes.add(cls)

            valid_boxes += 1

            if w * h > 0.8:
                large_boxes += 1

        boxes_per_image.append(valid_boxes)

        for cls in present_classes:
            image_counts[CLASSES[cls]] += 1

        has_organic = 0 in present_classes

        has_recyclable = any(
            cls != 0 for cls in present_classes
        )

        if has_organic and has_recyclable:
            image_types["mixed"] += 1

        elif has_organic:
            image_types["organic_only"] += 1

        elif has_recyclable:
            image_types["recyclable_only"] += 1

        else:
            image_types["empty"] += 1

    print(f"\n{'=' * 50}")
    print(f"SPLIT: {split.upper()}")
    print(f"{'=' * 50}")

    print("Total images:", len(images))

    print("\nBounding boxes per class:")
    for cls in CLASSES:
        print(f"  {cls}: {box_counts[cls]}")

    print("\nImages containing each class:")
    for cls in CLASSES:
        print(f"  {cls}: {image_counts[cls]}")

    print("\nImage composition:")
    for name in [
        "organic_only",
        "recyclable_only",
        "mixed",
        "empty",
    ]:
        print(f"  {name}: {image_types[name]}")

    print("\nAnnotation quality:")
    print("  Missing labels:", missing_labels)
    print("  Invalid annotations:", invalid_annotations)
    print("  Duplicate annotations:", duplicate_annotations)
    print("  Boxes covering >80% of image:", large_boxes)

    if boxes_per_image:
        print("  Median boxes/image:", median(boxes_per_image))
        print("  Maximum boxes/image:", max(boxes_per_image))

    print("\nImage diversity:")
    print("  Unique image hashes:", len(hashes[split]))
    print("  Unique source names:", len(source_names[split]))


for split, root in SPLITS.items():
    audit_split(split, root)


print(f"\n{'=' * 50}")
print("POTENTIAL DATA LEAKAGE")
print(f"{'=' * 50}")

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test"),
]:
    shared_hashes = hashes[a] & hashes[b]
    shared_names = source_names[a] & source_names[b]

    print(f"\n{a} vs {b}:")
    print("  Identical images:", len(shared_hashes))
    print("  Shared source names:", len(shared_names))

    if shared_names:
        print("  Examples:", sorted(shared_names)[:5])

print("\nAudit completed successfully.")

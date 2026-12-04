from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import math

ROOT = Path("check/v2_audit")

TILE = 320
CAPTION = 30
COLS = 4

for group in ["dense", "simple_organic", "mixed"]:

    files = sorted((ROOT / group).glob("*.jpg"))

    if not files:
        print(f"No images found: {group}")
        continue

    rows = math.ceil(len(files) / COLS)

    canvas = Image.new(
        "RGB",
        (COLS * TILE, rows * (TILE + CAPTION)),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for i, path in enumerate(files):

        img = Image.open(path).convert("RGB")

        img = ImageOps.contain(img, (TILE, TILE))

        x = (i % COLS) * TILE
        y = (i // COLS) * (TILE + CAPTION)

        canvas.paste(
            img,
            (
                x + (TILE - img.width) // 2,
                y + (TILE - img.height) // 2
            )
        )

        draw.text(
            (x + 10, y + TILE + 8),
            f"{group} - {path.stem}",
            fill="black"
        )

    output = ROOT / f"{group}_contact.jpg"

    canvas.save(output, quality=95)

    print("Created:", output)

print("Done!")

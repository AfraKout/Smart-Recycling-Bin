from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path.cwd()
OUTPUT = ROOT / "data" / "kaggle_v2"
OUTPUT.mkdir(parents=True, exist_ok=True)

DATASET = ROOT / "data" / "garbage3_v2"

assert DATASET.is_dir()
assert (ROOT / "training/recycle/v2/train_recycle_v2.py").is_file()

# 1. Package the complete V2 dataset.
dataset_zip = OUTPUT / "garbage3_v2.zip"

print("Packaging V2 dataset...")

with ZipFile(dataset_zip, "w", ZIP_DEFLATED) as z:
    for path in sorted(DATASET.rglob("*")):
        if path.is_file():
            z.write(
                path,
                path.relative_to(DATASET).as_posix()
            )

# 2. Package the training code and shared model code.
project_zip = OUTPUT / "smart-recycling-bin-v2.zip"

print("Packaging V2 training code...")

with ZipFile(project_zip, "w", ZIP_DEFLATED) as z:
    for folder in ["training", "shared"]:
        for path in sorted((ROOT / folder).rglob("*")):
            if (
                path.is_file()
                and path.suffix in {".py", ".json"}
                and "__pycache__" not in path.parts
            ):
                z.write(
                    path,
                    path.relative_to(ROOT).as_posix()
                )

# 3. Verify both archives.
for archive in [dataset_zip, project_zip]:
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert all("\\" not in n for n in z.namelist())

        print(f"\nArchive: {archive.name}")
        print(f"Files: {len(z.namelist())}")
        print(f"Size: {archive.stat().st_size / 1024**2:.2f} MB")
        print("ZIP verification: PASSED")

print("\nReady for Kaggle!")
print(OUTPUT)

# Recycle service — training and evaluation

This directory contains the experiments for the Smart Recycling Bin detector responsible for distinguishing organic waste (`organique`) from recyclable waste (`recyclable`). The selected deployment checkpoint is **V3, epoch 4**.

## Organization

```text
training/
├── configs/recycle.json
├── dataset.py
├── train.py
├── evaluate.py
├── check_dataset.py
└── recycle/
    ├── README.md
    ├── v1/
    │   └── prepare_recycle_subset.py
    ├── v2/
    │   ├── audit_recycle_v2.py
    │   ├── prepare_recycle_v2.py
    │   ├── review_recycle_v2.py
    │   ├── package_recycle_v2.py
    │   └── train_recycle_v2.py
    └── v3/
        ├── audit_recycle_v3.py
        ├── audit_recycle_v3_corrected.py
        ├── prepare_recycle_v3.py
        ├── annotate_household.py
        └── recycle_v3.ipynb
```

The common training utilities and model implementation in `shared/` remain shared across detectors. Version-specific experiments are isolated here.

## Model and annotation format

All three versions use Faster R-CNN with a MobileNetV3-Large FPN backbone. The detector uses two foreground classes and a background class. Bounding boxes are stored in normalized YOLO detection format (`class_id center_x center_y width height`); this is an annotation format, not the detector architecture.

| Source ID | Source label | Detector label |
|---:|---|---|
| 0 | BIODEGRADABLE | organique |
| 1 | CARDBOARD | recyclable |
| 2 | GLASS | recyclable |
| 3 | METAL | recyclable |
| 4 | PAPER | recyclable |
| 5 | PLASTIC | recyclable |

The service returns bounding boxes in original-image pixel coordinates. Organic predictions map to the brown bin; generic recyclable predictions map to the yellow bin. The fusion layer can refine the sorting decision using the specialized material and bottle detectors, including the green bin for glass. Mock responses are excluded when at least one real model responds.

## Data sources

| Dataset | Role | License declared by export |
|---|---|---|
| [Garbage Classification 3, v2](https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2) | Original dataset for V1–V3 | CC BY 4.0 |
| [Organic Merged, v2](https://universe.roboflow.com/tupt-ytg9d/organic-merged/dataset/2) | Targeted food-scrap enrichment for V3 | CC BY 4.0 |
| [Garbage Identification, v1](https://universe.roboflow.com/ce301-cqhh4/garbage-identification-wmdmq/dataset/1) | Additional organic and recyclable images for V3 | CC BY 4.0 |

Retain the original dataset attribution files and the V3 selection manifest with the dataset archives. Export license declarations do not independently verify the rights status of every source photograph.

| Split / annotation count | V1 | V2 | V3 |
|---|---:|---:|---:|
| Unique training images | 1,500 | 7,314 | 8,606 |
| Organic training boxes | 6,574 | 30,808 | 35,130 |
| Recyclable training boxes | 4,102 | 19,865 | 19,967 |
| Original validation images | 400 | 400 | 400 |
| Original test images | 1,042 | 1,042 | 1,042 |

V2 rejected 10 training images containing invalid annotations and increased exposure to simple organic and mixed-waste images. V3 retained the cleaned V2 training data and added 1,292 selected images: 1,216 organic-only and 76 recyclable-only. The added data include 418 banana-peel and 133 apple-core image occurrences across the selected source classes.

V3 preparation converted valid segmentation polygons to enclosing bounding boxes, rejected invalid or ambiguous examples, and used exact hashes, source names, perceptual hashes and session/category caps to limit repetition and potential leakage. These heuristics cannot guarantee absence of transformed duplicates or missing annotations. The original validation and test sets were retained unchanged from V2.

## Training experiments

| Setting | V1 | V2 | V3 |
|---|---|---|---|
| Initialization | COCO pretrained detector | COCO pretrained detector | V2 checkpoint |
| Epochs | 8 | 20 | 5 |
| Batch size | 4 | 4 | 4 |
| Optimizer | SGD | SGD | SGD |
| Image exposures per epoch | 1,500 | 8,766 | 9,822 |
| Learning rate | 0.01 initially | 0.005 heads / 0.001 backbone | 0.001 heads / 0.0002 unfrozen backbone |

V3 repeats the 1,216 newly added organic images once per epoch. Inspired by the course practicals, epochs 1–2 freeze the backbone and train the RPN and RoI heads. Epochs 3–5 unfreeze the final four MobileNet backbone blocks and the FPN. The optimizer is recreated at the phase transition, batch-normalization statistics are held fixed, gradients are clipped at norm 5, and learning rates are halved in epoch 5. Classification, box regression, RPN objectness and RPN box regression losses are recorded independently.

The selected V3 checkpoint maximizes `0.6 * organic_AP + 0.4 * recyclable_AP` on the household validation split, using per-class AP averaged over IoU thresholds 0.50–0.95. Epoch 4 was selected. The confidence and class-agnostic postprocessing NMS thresholds were retained at 0.50 after comparing six configurations on validation data.

## Household benchmark

An additional 60-photo collection (59 Flickr, 1 Pexels) was manually annotated. Three unannotated photographs were excluded, leaving **29 validation and 28 test images**. The collection includes organic-only, recyclable-only, mixed-waste and background scenes. Background images may have empty annotation files; skipped images must not be treated as background.

Photographers were separated by split and exact/perceptual duplicate checks were performed against available datasets. The V1 subset was absent during the collection check; transformed duplicates may still evade detection. Keep `sources.csv`, `verification.json`, the annotations and the source attribution alongside the benchmark archive. The benchmark is not training data.

## Results

All values below are percentages, except error counts. AP and mAP measure object detection, not classification accuracy. Per-class AP uses IoU 0.50–0.95.

### Household validation (29 images)

| Metric | V1 | V2 | V3 (epoch 4) |
|---|---:|---:|---:|
| mAP@0.50 | 19.81 | 20.71 | **27.31** |
| mAP@0.50:0.95 | 8.23 | 8.63 | **10.80** |
| Organic AP | 10.56 | 11.12 | **14.54** |
| Recyclable AP | 5.91 | 6.13 | **7.06** |

### Held-out household test (28 images)

| Metric | V1 | V2 | V3 (epoch 4) |
|---|---:|---:|---:|
| mAP@0.50 | 15.47 | 15.59 | **20.02** |
| mAP@0.50:0.95 | 6.34 | 6.48 | **7.82** |
| Organic AP | 11.40 | 11.62 | **13.92** |
| Recyclable AP | 1.28 | 1.34 | **1.72** |
| Organic precision | 27.37 | 27.21 | **34.44** |
| Organic recall | 46.67 | 35.24 | **49.52** |
| Organic F1 | 34.51 | 30.71 | **40.62** |
| Recyclable precision | **17.39** | 11.93 | 15.15 |
| Recyclable recall | 9.26 | **12.04** | 9.26 |
| Recyclable F1 | **12.08** | 11.98 | 11.49 |
| Macro F1 | 23.30 | 21.34 | **26.06** |
| Organic → recyclable errors | 7 | 15 | **3** |
| Recyclable → organic errors | **1** | **1** | 7 |
| False positives | 225 | 291 | **211** |

Operational metrics use confidence 0.50, postprocessing NMS IoU 0.50 and greedy class-agnostic matching at IoU 0.50. They are distinct from standard AP evaluation.

### Original dataset test (1,042 images)

| Metric | V1 | V2 | V3 (epoch 4) |
|---|---:|---:|---:|
| mAP@0.50 | 35.28 | **38.58** | 37.00 |
| mAP@0.50:0.95 | 23.40 | **25.62** | 24.50 |
| Organic AP | 5.58 | **5.87** | 4.36 |
| Recyclable AP | 41.22 | **45.36** | 44.65 |

## Final model decision and limitations

V3 is selected for the academic prototype because it achieves the highest household test mAP and macro F1, reduces matched organic-to-recyclable errors from 15 to 3 relative to V2 (80%), and improves organic recall by 14.28 percentage points. V2 remains stronger on the original dataset. V3 did not meet the proposed +10 percentage-point organic validation AP target; its gain was +3.42 points.

V3 still has low absolute AP and recyclable recall, more recyclable-to-organic errors on the household test, overlapping/oversized boxes and failures in cluttered scenes. In the original qualitative regression image, it correctly predicts the banana peel as organic with score 0.990, but misclassifies the apple core and misses the watermelon rind as an individual object. A high model score is not a guarantee of correctness. The small, manually annotated benchmark and potential annotation inconsistency limit generalization claims. The original test dataset is heavily imbalanced (49 organic vs 3,514 recyclable boxes), with no organic-only images. No production reliability or statistical significance is claimed.

## Reproduction

Run commands from the repository root, in the project virtual environment. Use a GPU environment such as Kaggle for training. The original data and versioned model archives are maintained separately on the team's shared Drive; they are not stored in Git.

Expected data directories: `data/garbage3`, `data/garbage3_subset`, `data/garbage3_v2`, `data/organic_extra`, `data/garbage_extra`, `data/garbage3_v3`, `data/household_benchmark` and `data/mes_images` (qualitative regression photographs).

### V1

Use the subset preparation script to reproduce the 1,500/400/1,042 split (review existing output directories before running it), then the shared trainer:

```bash
python training/recycle/v1/prepare_recycle_subset.py
python training/train.py --config training/configs/recycle.json --data data/garbage3_subset --epochs 8 --batch-size 4 --lr 0.01 --workers 2 --out-dir runs/recycle_v1
```

### V2

```bash
python training/recycle/v2/audit_recycle_v2.py
python training/recycle/v2/prepare_recycle_v2.py
python training/recycle/v2/train_recycle_v2.py --dry-run
python training/recycle/v2/train_recycle_v2.py --help
```

Use the V2 trainer and archived experiment settings to reproduce the GPU run. The packaging script is available for creating Kaggle inputs; review its paths and output destinations before execution.

### V3

```bash
python training/recycle/v3/audit_recycle_v3_corrected.py
python training/recycle/v3/prepare_recycle_v3.py
python training/check_dataset.py --config training/configs/recycle.json --data data/garbage3_v3
```

The preparation script expects the V2 dataset and the additional exports and refuses to overwrite an existing V3 dataset. To reproduce benchmark annotation, use `python training/recycle/v3/annotate_household.py --split valid` (or `--split test`). Prefer the archived manual labels for exact reproduction.

Use `v3/recycle_v3.ipynb` on Kaggle with the project code, V3 dataset, annotated household benchmark and the two versioned checkpoints named `v1.pth` and `v2.pth`. Attach the original ten photographs for the qualitative comparison. The notebook includes training, validation-based checkpoint selection and threshold comparisons, and final test evaluation. The archived run outputs are the source of the reported metrics; reorganized scripts have not been fully retrained end to end.

## Deployment and integration

Copy the selected V3 `best_household.pth` checkpoint (exported as `model.pth`) into:

```text
services/recycle-service/model/model.pth
```

Keep a backup of the prior checkpoint and restart the service after replacing it. The model weights remain ignored by Git.

On Windows:

```powershell
python -m pytest -v
.\run_all.bat
```

- Swagger: `http://localhost:8002/docs`
- Health: `http://localhost:8002/health`
- Streamlit: `http://localhost:8501`

Local verification: all 16 automated tests passed after reorganizing the training directory, with one Starlette/httpx deprecation warning. The deployed model reproduced the five detections from the Kaggle regression image, with minor numerical differences; one Swagger request reported 675 ms. Streamlit correctly excluded mock predictions. Full integration with the two other trained detectors was not yet verified at this checkpoint.

## Archived artifacts

Keep V1, V2 and V3 checkpoints, training histories, notebooks with original outputs, dataset manifests, source attribution and benchmark metrics in the shared Drive. The V3 final archive includes the selected model, history, inference comparison, household test metrics, original test metrics and qualitative predictions. Do not commit weights, dataset archives or benchmark photographs to Git.

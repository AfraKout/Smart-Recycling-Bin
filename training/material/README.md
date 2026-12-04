# Détecteur matériau (material-service) — Afra

## Données
- **Trash Detection Dataset** (Mendeley, CC BY 4.0), format YOLO.
- 3 565 images train, 1 008 valid, 505 test.
- Classes du dataset : BIODEGRADABLE, CARDBOARD, GLASS, METAL, PAPER, PLASTIC.
- Nos classes : carton, papier, plastique, metal, verre. BIODEGRADABLE est retirée (gérée par recycle-service).
- Config : `training/configs/material.json`.

## Modèle
- `fasterrcnn_mobilenet_v3_large_fpn` (torchvision), poids COCO.
- Dernière couche (`FastRCNNPredictor`) remplacée : 5 classes + fond = 6 sorties.

## Entraînement (Kaggle, GPU T4)
```
python training/train.py --config training/configs/material.json --data <CUSTOM_DATASET> --epochs 12 --lr 0.005 --out-dir /kaggle/working/material
```
- SGD (momentum 0,9), batch 4, flip horizontal + luminosité, lr ÷10 après 70 % des époques.
- Meilleur modèle : époque 9 (mAP@0.5 validation = 0,59). Arrêt à l'époque 10 (perte infinie), corrigé depuis dans `train.py`.

## Résultats sur le test (505 images)

| Essai | Images train | lr | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| 1 | 1 500 | 0,01 | 0,11 | 0,08 |
| 2 (retenu) | 3 565 | 0,005 | **0,48** | **0,32** |

mAP@0.5:0.95 par classe (essai 2) : metal 0,41 · papier 0,36 · carton 0,33 · plastique 0,30 · verre 0,22.

## Utilisation
Copier `model.pth` dans `services/material-service/model/` (ne jamais le dézipper), puis `run_all.bat`.
`GET http://localhost:8001/health` doit afficher `"mode": "model"`.

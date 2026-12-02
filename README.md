# ♻️ Smart Recycling Bin

Détecter chaque déchet sur une photo et indiquer le bon bac (**jaune**, **vert** ou **marron**),
avec trois détecteurs d'objets Faster R-CNN en microservices indépendants. **Sans YOLO** :
le modèle vient de torchvision et la boucle d'entraînement est écrite par nous.

| Étudiant | Service | Port | Classes | Dataset |
|---|---|---|---|---|
| Afra | `material-service` | 8001 | carton, papier, plastique, metal, verre | Trash Detection Dataset (Mendeley) |
| Adam | `recycle-service` | 8002 | organique, recyclable | GARBAGE CLASSIFICATION 3 (Roboflow) |
| Khaled | `bottle-service` | 8003 | canette_alu, bouteille_pet, bouteille_verre, bouteille_lait_hdpe | Drinking Waste Classification (Kaggle) |
| Tous | page Streamlit | 8501 | fusion des boîtes + arbre « quel bac ? » | – |

## Arborescence

```
smart-recycling-bin/
├── shared/                 code commun
│   ├── model.py            Faster R-CNN MobileNetV3, sauvegarde/chargement, seuil 0,5 + NMS
│   └── api.py              l'API FastAPI commune (contrat JSON + réponses fictives)
├── services/
│   ├── material-service/   app.py, requirements.txt, Dockerfile, model/model.pth
│   ├── recycle-service/    idem
│   └── bottle-service/     idem
├── app/
│   ├── streamlit_app.py    la page web (appelle les 3 services en parallèle)
│   └── fusion.py           IoU, fusion des boîtes, arbre « quel bac ? »
├── training/
│   ├── dataset.py          classe Dataset PyTorch (.txt -> boîtes x1,y1,x2,y2 + remap des classes)
│   ├── train.py            notre boucle d'entraînement (SGD, flip + luminosité)
│   ├── evaluate.py         mAP@0.5, mAP@0.5:0.95, mAP par classe (torchmetrics) + nos photos
│   ├── check_dataset.py    vérifier un dataset avant d'entraîner
│   ├── colab_train.ipynb   le notebook Colab prêt à l'emploi
│   └── configs/            une config JSON par détecteur (classes + remap)
├── tests/                  pytest : contrat des services + fusion
├── docker-compose.yml      lancement unique avec Docker
└── run_all.sh / .bat       lancement unique sans Docker
```

## 1. Démarrage rapide (sans modèle : réponses fictives)

Tant que `services/<service>/model/model.pth` n'existe pas, chaque service renvoie des **boîtes
factices** au bon format. La page Streamlit fonctionne donc dès le jour 1.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh                         # Windows : run_all.bat
```

Ouvrir http://localhost:8501. Ou bien, avec Docker : `docker compose up --build`.

Tester un service seul :

```bash
uvicorn app:app --app-dir services/bottle-service --port 8003
curl http://localhost:8003/health
curl -F "image=@ma_photo.jpg" http://localhost:8003/predict
```

Lancer les tests : `pytest`

## 2. Le contrat (figé : ne pas le changer sans prévenir les autres)

`POST /predict` (multipart, champ `image`) :

```json
{
  "service": "bottle-service",
  "model": "fasterrcnn_mobilenet_v3",
  "detections": [
    { "box": [112, 40, 298, 510], "label": "bouteille_verre", "score": 0.91 }
  ],
  "temps_ms": 230
}
```

- `box` = `[x1, y1, x2, y2]` en pixels de l'image envoyée.
- `model` vaut `"mock"` tant que le service répond avec des boîtes factices.
- Seules les boîtes avec `score >= 0.5` sont renvoyées, après NMS (une boîte par objet).

`GET /health` → `{"status": "ok", "service": "...", "mode": "model" | "mock", "classes": [...]}`

## 3. Entraîner son détecteur (Colab)

Même méthode pour les trois, chacun avec sa config :
`training/configs/material.json`, `recycle.json` ou `bottle.json`.

### a. Préparer le dataset

Le code attend le format « YOLO » (c'est l'export standard de Roboflow, et le format du dataset Kaggle) :

```
data/mon_dataset/
    train/images/*.jpg   train/labels/*.txt
    valid/images/*.jpg   valid/labels/*.txt
    test/images/*.jpg    test/labels/*.txt
```

Une ligne par objet dans chaque `.txt` : `indice_classe cx cy w h` (valeurs entre 0 et 1).

- **Roboflow (Adam)** : *Download Dataset → Format YOLOv8*. Le format est bon tel quel
  (on utilise seulement les fichiers, pas YOLO).
- **Kaggle (Khaled)** : images et `.txt` sont dans le même dossier : les répartir dans
  `train/valid/test` (70/15/15), images dans `images/`, `.txt` dans `labels/`.
- **Mendeley (Afra)** : si les annotations ne sont pas au format YOLO, les convertir
  (ou importer le dataset dans Roboflow et l'exporter en YOLOv8).

Ensuite, **vérifier l'ordre des classes** : dans la config, `source_classes` doit suivre
exactement l'ordre des indices du dataset (voir `data.yaml` ou `classes.txt`). Le `remap`
dit en quoi chaque classe devient (`null` = retirée, comme BIODEGRADABLE et ALL pour Afra).

```bash
python training/check_dataset.py --config training/configs/bottle.json --data data/drinking_waste --show 5
```

Regarder les images dessinées dans `check/` : si une canette est marquée « bouteille_verre »,
l'ordre de `source_classes` est faux.

Garder 1 500 à 2 000 images d'entraînement (sinon l'entraînement est trop long sur Colab).

### b. Entraîner

Ouvrir `training/colab_train.ipynb` dans Colab (Exécution → GPU), ou :

```bash
python training/train.py --config training/configs/bottle.json --data data/drinking_waste \
    --epochs 12 --out-dir /content/drive/MyDrive/smart-bin/bottle
```

- Modèle : `fasterrcnn_mobilenet_v3_large_fpn`, poids COCO, dernière couche remplacée.
- SGD (lr 0,01, momentum 0,9), 10 à 15 époques, flip horizontal + luminosité.
- À chaque époque : `model.pth` (meilleur mAP@0.5), `last.pth` et `history.json` sur Drive.
- Colab s'est déconnecté ? Relancer la même commande avec `--resume .../last.pth`.
- Test rapide sur CPU avant Colab : `--epochs 1 --max-images 20`.

### c. Évaluer

```bash
python training/evaluate.py --model model.pth --config training/configs/bottle.json \
    --data data/drinking_waste --split test          # mAP@0.5, mAP@0.5:0.95, par classe
python training/evaluate.py --model model.pth --photos mes_photos/ --out-dir resultats/   # nos 10 photos
```

### d. Brancher le modèle

Copier `model.pth` dans `services/<votre-service>/model/model.pth` et relancer le service :
`/health` affiche alors `"mode": "model"`. Rien d'autre à changer, les classes sont stockées
dans le fichier. Les `.pth` ne vont pas dans Git (trop lourds) : les partager via Drive.

## 4. Fusion et « quel bac ? »

Dans `app/fusion.py` :

1. Les boîtes des 3 services qui se recouvrent (**IoU > 0,5**) désignent le même déchet.
2. En cas de désaccord, le plus spécialisé gagne : **bouteille > matériau > organique/recyclable** ;
   à égalité, le score le plus élevé.
3. L'arbre donne le bac :
   - `organique` → **marron**
   - `verre`, `bouteille_verre` → **vert**
   - tout le reste (recyclable, carton, papier, plastique, metal, canette, PET, HDPE) → **jaune**

Si un service ne répond pas, la page continue avec les deux autres et affiche un avertissement.

## Variables utiles

| Variable | Défaut | Rôle |
|---|---|---|
| `MODEL_PATH` | `services/<service>/model/model.pth` | autre emplacement du modèle |
| `CONF_THRESHOLD` | `0.5` | seuil de confiance des services |
| `NMS_IOU` | `0.5` | seuil de la NMS |
| `MATERIAL_URL`, `RECYCLE_URL`, `BOTTLE_URL` | `http://localhost:800x` | adresses vues par la page |

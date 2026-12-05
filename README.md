# ♻️ Smart Recycling Bin

Détecter des déchets sur une photo et indiquer le bac adapté (**jaune**, **vert** ou **marron**),
avec trois détecteurs d'objets Faster R-CNN en microservices indépendants. **Sans YOLO** :
le modèle vient de torchvision et la boucle d'entraînement est écrite par nous.

| Étudiant | Service | Port | Classes | Dataset |
|---|---|---|---|---|
| Afra | `material-service` | 8001 | carton, papier, plastique, metal, verre | Trash Detection Dataset (Mendeley) |
| Adam | `recycle-service` | 8002 | organique, recyclable | GARBAGE CLASSIFICATION 3 (Roboflow) |
| Khaled | `bottle-service` | 8003 | canette_alu, bouteille_pet, bouteille_verre, bouteille_lait_hdpe | Drinking Waste Classification (Kaggle) |
| Tous | page Streamlit | 8501 | analyse classique ou hiérarchique et attribution du bac | – |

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
│   ├── streamlit_app.py    interface française et inspection des objets
│   ├── cascade.py          propositions, recadrage, appariement et routage
│   ├── inference.py        client HTTP des détecteurs
│   └── fusion.py           IoU, fusion classique et règles de tri
├── training/
│   ├── dataset.py          classe Dataset PyTorch (.txt -> boîtes x1,y1,x2,y2 + remap des classes)
│   ├── train.py            notre boucle d'entraînement (SGD, flip + luminosité)
│   ├── evaluate.py         mAP@0.5, mAP@0.5:0.95, mAP par classe (torchmetrics) + nos photos
│   ├── compare_pipelines.py comparaison de bout en bout sur les mêmes photos
│   ├── check_dataset.py    vérifier un dataset avant d'entraîner
│   ├── colab_train.ipynb   le notebook Colab prêt à l'emploi
│   └── configs/            une config JSON par détecteur (classes + remap)
├── tests/                  pytest : contrat des services, fusion et cascade
├── docker-compose.yml      lancement unique avec Docker
└── run_all.sh / .bat       lancement unique sans Docker
```

## 1. Démarrage rapide

Placez les checkpoints existants dans `services/<service>/model/model.pth`. Sans
checkpoint, le service répond en mode fictif. L’analyse classique peut afficher
une démonstration lorsque seules des réponses fictives sont disponibles. Dès
qu’un vrai modèle répond, ses résultats sont les seuls pris en compte. La
cascade écarte toujours les réponses fictives.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
python -m pip install -r requirements.txt
bash run_all.sh                      # Windows : run_all.bat
```

Sous PowerShell, activez l’environnement avec `.\.venv\Scripts\Activate.ps1`
puis lancez `.\run_all.bat`. Avec Docker, lancez `docker compose up --build`.
Le lancement attend les réponses `/health` des trois services. Les scripts
affichent les adresses, le mode réel ou fictif et les erreurs de démarrage.
Fermez les anciennes instances de la pile avant de relancer les scripts.
Ouvrez http://localhost:8501, chargez une photo ou utilisez la caméra, choisissez
le mode et cliquez sur **Lancer l’analyse**. Le sélecteur d’objet réutilise le
résultat de la session.

Tester un service seul :

```bash
uvicorn app:app --app-dir services/bottle-service --port 8003
curl http://localhost:8003/health
curl -F "image=@ma_photo.jpg" http://localhost:8003/predict
```

Lancer les tests avec `python -m pytest`.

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

## 4. Analyse et « quel bac ? »

### Analyse classique

Les trois services reçoivent la photo complète en parallèle. La fusion regroupe
les boîtes avec une IoU supérieure à 0,50 et donne la priorité à **contenant →
matériau → catégorie**. À priorité égale, le score le plus élevé l’emporte.

### Analyse hiérarchique

1. **Localisation.** `recycle-service` reçoit la photo complète. La cascade
   rapproche uniquement les boîtes avec un fort recouvrement et des centres
   proches. Elle garde la boîte de référence et les sources qui la recouvrent.
   Les objets sont numérotés de haut en bas puis de gauche à droite pour un
   même ensemble de propositions. Chaque recadrage part de la photo sans
   annotations et ajoute une marge de 8 % par côté, limitée aux bords.
2. **Catégorie.** Un objet organique au-dessus du seuil va directement au bac
   marron. Un recyclable passe au matériau. Une catégorie sous le seuil peut
   être réévaluée sur le recadrage, puis est vérifiée par le service matériau.
   Chaque détecteur fonctionne toujours avec son checkpoint Faster R-CNN
   MobileNetV3 Large FPN existant. Sur le recadrage, il continue à produire
   des boîtes de détection.
3. **Matériau.** Une boîte doit avoir son centre dans l’objet, recouvrir
   suffisamment sa boîte de référence et lui correspondre mieux qu’aux
   voisins visibles. Les coordonnées de la boîte retenue sont remises dans le
   repère de la photo. Le carton et le papier vont au bac jaune sans appel au
   troisième détecteur. Le plastique, le métal et le verre passent au contenant.
4. **Contenant.** PET et PEHD sont compatibles avec le plastique, la canette
   aluminium avec le métal et la bouteille en verre avec le verre. Un désaccord
   est affiché et le matériau est conservé. Un sac plastique reste plastique
   si aucun contenant admissible n’est détecté.

Les objets sont traités en parallèle avec un nombre limité de tâches. Les
étapes d’un objet suivent leur ordre de dépendance. Les services sollicités,
les scores, les étapes non nécessaires, les indisponibilités et les raisons
de décision sont visibles dans la galerie.

### Localisation assistée et replis

| Mode | Appels supplémentaires sur la photo complète |
|---|---|
| Stricte | Aucun. Seules les propositions de `recycle-service` initialisent des objets. |
| Secours si aucun objet | `material-service` et `bottle-service` sont sollicités si aucune proposition réelle et valide n’est disponible, y compris après une panne du premier service. |
| Assistée | Les deux détecteurs spécialisés sont toujours sollicités pour rechercher des objets manqués. |

Les appels supplémentaires fournissent des **boîtes de localisation**. Le
matériau et le contenant doivent encore être vérifiés sur le recadrage. Une
boîte ajoutée reste visible même si aucune classe utilisable n’est obtenue.

- Si le service matériau répond avec le modèle réel et sans matériau fiable
  pour l’objet, un recyclable suffisamment étayé reçoit le jaune générique.
  Ce repli peut mal orienter le verre.
- Si le service matériau est indisponible ou fictif, un objet établi comme
  recyclable peut passer au détecteur de contenants sur son recadrage. Un
  sous-type associé à l’objet et au-dessus du seuil de secours est affiché
  comme provisoire. La catégorie recyclable est conservée et le bac reste
  indéterminé sans vérification du matériau. L’interface détaille la cause
  technique dans « Erreurs des services ».
- Une catégorie organique qui franchit le seuil sur le recadrage seul peut
  être retenue en repli si aucun matériau recevable ne la contredit. Si les
  deux étapes produisent des décisions incompatibles, l’objet reste incertain.
- Un matériau fiable reste utilisable si le contenant manque ou si son
  service est indisponible. Un objet sans décision fiable reste sans bac.
- `which_bin()` applique les règles existantes aux étiquettes retenues.
  Organique → **marron**, verre et bouteille en verre → **vert**, autres
  étiquettes reconnues → **jaune**.

Les seuils ci-dessous donnent un profil avec abstention. Comparez les valeurs
sur un jeu de validation représentatif et figez-les pour chaque mesure sur
le jeu test. Les scores ne sont pas des probabilités calibrées. Les
détections filtrées par le seuil ou la NMS du service ne peuvent pas être
récupérées par un seuil de cascade. Un premier recadrage trop serré ou une
localisation manquée peut limiter les étapes ultérieures. La recherche assistée
peut ajouter des faux positifs. Des boîtes très proches, ou des vues différentes
d’un même objet, peuvent dépasser les limites de l’appariement géométrique.

Exemple de fichier JSON référencé par `CASCADE_CONFIG` ou par `--config` lors
de l’évaluation. Les clés omises utilisent les valeurs par défaut.

```json
{
  "organic_score": 0.70,
  "recyclable_score": 0.60,
  "material_score": 0.60,
  "bottle_score": 0.65,
  "bottle_fallback_score": 0.85,
  "supplemental_score": 0.65,
  "duplicate_iou": 0.80,
  "match_iou": 0.45,
  "neighbor_margin": 0.10,
  "crop_margin": 0.08,
  "recheck_category": true,
  "workers": 2
}
```

### Comparer les pipelines

Avec les trois checkpoints en mode réel, depuis la racine du dépôt.

```bash
python -m training.compare_pipelines --data data/household_benchmark --split valid
python -m training.compare_pipelines --data data/household_benchmark --split test --output data/pipeline_comparison_test.json
```

Le script compare les trois modes sur chaque photo, alterne leur ordre et
exclut de la latence une requête d’échauffement par service. Il ignore les
photos sans fichier d’annotation et inclut les fonds annotés avec un fichier
vide. L’évaluation associe les boîtes et annotations une à une à IoU ≥ 0,50
avant de comparer les classes. Elle donne rappel, faux positifs, objets manqués,
exactitudes, nombre d’appels `/predict` et latence de bout en bout. Les taux
sur objets appariés mesurent la classification après localisation. Les taux
sur toutes les annotations comptent également les objets manqués.

Le benchmark domestique conserve le matériau dans ses annotations sources
à six classes. Le rapport peut donc mesurer le matériau recyclable et le bac
attendu. Un sous-type prédit est ramené à son matériau pour cette mesure.
L’annotation du sous-type PET, PEHD, verre ou aluminium nécessiterait un jeu
dédié. `--annotations coarse` ramène les six indices à organique/recyclable
et limite la mesure du bac aux annotations organiques.

#### Vérification des seuils sur la validation domestique

Sur les 29 photos de validation (278 annotations), la cascade stricte a
apparié 106 objets avec les deux profils. Les seuils du README donnent
75 bacs corrects et 33 objets sans bac, parmi toutes les prédictions. En
fixant `organic_score`, `recyclable_score`, `material_score` et
`bottle_score` à 0,50, on obtient 81 bacs corrects et aucune abstention.
Les deux profils donnent huit matériaux corrects. Le profil par défaut
conserve une possibilité d’abstention lorsque les preuves sont faibles.
Cette comparaison de deux profils donne une indication du compromis, avec
des seuils encore configurables pour des usages différents.

#### Résultats sur le test domestique

Les mêmes 28 photos annotées totalisent 321 objets, dont 216 recyclables avec
un matériau. Deux photos sans annotation ont été écartées. Les trois services
utilisaient les checkpoints du dépôt sur CPU, avec deux threads de calcul
configurés par service et un délai HTTP de 120 s pour ce relevé.

| Mesure | Classique | Stricte | Assistée |
|---|---:|---:|---:|
| Rappel de localisation | 27,41 % | 25,23 % | 26,48 % |
| Faux positifs | 231 | 203 | 240 |
| Objets manqués | 233 | 240 | 236 |
| Catégorie correcte sur objets appariés | 84,09 % | 83,95 % | 75,29 % |
| Catégorie correcte sur toutes les annotations | 23,05 % | 21,18 % | 19,94 % |
| Matériau correct sur recyclables appariés | 22,58 % | 38,46 % | 20,69 % |
| Matériau correct sur toutes les annotations recyclables | 3,24 % | 4,63 % | 2,78 % |
| Bac correct sur objets appariés | 76,14 % | 77,78 % | 69,41 % |
| Bac correct sur toutes les annotations | 20,87 % | 19,63 % | 18,38 % |
| Appels `/predict` au total | 84 | 329 | 421 |
| Latence médiane par image | 1,78 s | 3,42 s | 5,48 s |
| Latence moyenne par image | 1,90 s | 6,16 s | 8,30 s |

Sur ce jeu, la cascade stricte donne davantage de matériaux corrects et
réduit les faux positifs. Le mode classique attribue le bon bac à un plus
grand nombre d’objets sur l’ensemble des annotations. L’assistance
retrouve quatre objets supplémentaires par rapport au mode strict et
ajoute 37 faux positifs. Les latences décrivent ce poste de travail et cette
exécution. Elles dépendent du nombre de propositions par photo et de la
charge de la machine.

### Diagnostic des recadrages sur la validation

Le diagnostic compare chaque détecteur sur la photo complète, le recadrage
automatique et le recadrage issu d’une annotation revue. Il vérifie les
classes des checkpoints, journalise les rejets et teste plusieurs marges.
Le manifeste borne l’expérience au split `valid` et distingue les photos
revues intégralement des cas partiels.

```bash
python -m training.oracle_crops --output data/household_benchmark/oracle_crops_valid.json
```

Le diagnostic charge directement les checkpoints locaux avec le même
post-traitement que les services. Voir les [résultats et limites du
diagnostic](training/oracle_crop_findings.md).

## Variables utiles

| Variable | Défaut | Rôle |
|---|---|---|
| `MODEL_PATH` | `services/<service>/model/model.pth` | autre emplacement du modèle |
| `CONF_THRESHOLD` | `0.5` | seuil de confiance des services |
| `NMS_IOU` | `0.5` | seuil de la NMS |
| `MATERIAL_URL`, `RECYCLE_URL`, `BOTTLE_URL` | `http://127.0.0.1:800x` | adresses vues par la page |
| `CASCADE_CONFIG` | paramètres intégrés | chemin du fichier JSON de la cascade |
| `PREDICT_TIMEOUT_S` | `30` | délai de lecture d’une réponse `/predict`, en secondes. Le délai de connexion est plafonné à 2 s. |

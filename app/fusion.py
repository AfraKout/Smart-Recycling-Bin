"""Fusion des boîtes des 3 services + arbre « quel bac ? » (partie d'Adam).

Pur Python, sans Streamlit : testable avec pytest (voir tests/test_fusion.py).

Étapes :
1. On met toutes les détections des 3 services dans une seule liste.
2. Les boîtes qui se recouvrent (IoU > 0,5) désignent le même déchet -> un groupe.
3. Dans chaque groupe, le service le plus spécialisé décide :
   bouteille > matériau > organique/recyclable. À égalité, le score le plus élevé.
4. L'arbre donne le bac : organique -> marron, verre -> vert, le reste recyclable -> jaune.
"""

IOU_THRESHOLD = 0.5

# Plus le nombre est petit, plus le service est spécialisé (il gagne).
PRIORITY = {"bottle-service": 0, "material-service": 1, "recycle-service": 2}

BIN_COLORS = {"marron": "#8B5A2B", "jaune": "#F2C200", "vert": "#2E8B57"}


def iou(a, b):
    """Intersection over Union de deux boîtes [x1, y1, x2, y2]."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def which_bin(label):
    """Arbre « quel bac ? » pour une étiquette, quel que soit le service."""
    if label == "organique":
        return "marron"
    if label in ("verre", "bouteille_verre"):
        return "vert"
    # recyclable, carton, papier, plastique, metal, canette_alu, bouteille_pet, bouteille_lait_hdpe
    return "jaune"


def fuse(responses, iou_threshold=IOU_THRESHOLD):
    """responses = liste des réponses JSON des services qui ont répondu.

    Renvoie une liste de déchets :
    {"box", "label", "score", "bin", "decided_by", "votes": {service: (label, score)}}
    """
    # Ne jamais mélanger les prédictions réelles et fictives.
    # Si au moins un modèle réel répond, ignorer les services mock.
    real_responses = [
        resp for resp in responses
        if resp.get("model") not in (None, "mock")
    ]

    if real_responses:
        responses = real_responses

    # 1. Liste à plat, la plus spécialisée et la plus sûre d'abord.
    all_dets = []

    for resp in responses:
        for det in resp.get("detections", []):
            all_dets.append({
                **det,
                "service": resp["service"]
            })
    all_dets.sort(key=lambda d: (PRIORITY.get(d["service"], 99), -d["score"]))

    # 2. Groupes : chaque détection rejoint le premier groupe dont la boîte
    #    de référence la recouvre assez, sinon elle crée un nouveau groupe.
    groups = []
    for det in all_dets:
        for group in groups:
            if iou(group[0]["box"], det["box"]) > iou_threshold:
                group.append(det)
                break
        else:
            groups.append([det])

    # 3 + 4. Le premier élément du groupe est déjà le gagnant (tri plus haut).
    objects = []
    for group in groups:
        winner = group[0]
        votes = {}
        for det in group:  # meilleure détection de chaque service dans ce groupe
            if det["service"] not in votes:
                votes[det["service"]] = (det["label"], det["score"])
        objects.append(
            {
                "box": winner["box"],
                "label": winner["label"],
                "score": winner["score"],
                "bin": which_bin(winner["label"]),
                "decided_by": winner["service"],
                "votes": votes,
            }
        )
    return objects

"""Localisation, recadrage et routage des objets, indépendants de Streamlit."""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

from .fusion import fuse, iou, which_bin
from .inference import BOTTLE, MATERIAL, RECYCLE, SERVICES, ServiceCall, call_parallel
from .inference import encode_image, predict_service

BOTTLE_MATERIAL = {
    "canette_alu": "metal",
    "bouteille_pet": "plastique",
    "bouteille_verre": "verre",
    "bouteille_lait_hdpe": "plastique",
}
LABELS = {
    RECYCLE: {"organique", "recyclable"},
    MATERIAL: {"carton", "papier", *BOTTLE_MATERIAL.values()},
    BOTTLE: set(BOTTLE_MATERIAL),
}
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class CascadeConfig:
    organic_score: float = 0.70
    recyclable_score: float = 0.60
    material_score: float = 0.60
    bottle_score: float = 0.65
    bottle_fallback_score: float = 0.85
    supplemental_score: float = 0.65
    duplicate_iou: float = 0.80
    match_iou: float = 0.45
    neighbor_margin: float = 0.10
    crop_margin: float = 0.08
    recheck_category: bool = True
    workers: int = 2

    def __post_init__(self):
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError("workers doit être un entier positif.")
        if type(self.recheck_category) is not bool:
            raise ValueError("recheck_category doit être un booléen.")
        for name, value in vars(self).items():
            if name not in {"workers", "recheck_category"}:
                if type(value) not in (float, int) or not 0 <= value <= 1:
                    raise ValueError(f"{name} doit être compris entre 0 et 1.")
        if min(self.duplicate_iou, self.match_iou) <= 0:
            raise ValueError("Les seuils d'IoU doivent être strictement positifs.")

    @classmethod
    def load(cls, path=None):
        path = path or os.environ.get("CASCADE_CONFIG")
        return cls(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else cls()


@dataclass(frozen=True)
class Prediction:
    box: Box
    label: str
    score: float


@dataclass(frozen=True)
class Rejection:
    prediction: Prediction
    reason: str
    target_iou: float | None = None
    neighbor_iou: float | None = None
    reference: Box | None = None


@dataclass(frozen=True)
class Stage:
    status: str
    reason: str
    prediction: Prediction | None = None
    call: ServiceCall | None = None
    rejections: tuple[Rejection, ...] = ()


@dataclass
class Proposal:
    anchor: Prediction
    provenance: dict[str, Prediction]


@dataclass
class ObjectResult:
    id: int
    box: Box
    crop_box: Box
    provenance: dict[str, Prediction]
    stages: dict[str, Stage] = field(default_factory=dict)
    label: str | None = None
    bin: str | None = None
    status: str = "uncertain"
    reason: str = ""
    score: float | None = None

    def decide(self, label, status, reason, *, score=None, assign_bin=True):
        self.label = label
        self.bin = which_bin(label) if assign_bin and label is not None else None
        self.status = status
        self.reason = reason
        self.score = score
        return self


@dataclass
class Analysis:
    objects: list[ObjectResult]
    image_calls: list[ServiceCall]
    elapsed_ms: float
    demo: bool = False

    @property
    def calls(self):
        return self.image_calls + [
            stage.call for obj in self.objects for stage in obj.stages.values()
            if stage.call is not None
        ]


def clip_box(box, size):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(type(value) in (int, float) and math.isfinite(value) for value in box):
        return None
    x1, y1, x2, y2 = box
    width, height = size
    clipped = (max(0, math.floor(x1)), max(0, math.floor(y1)),
               min(width, math.ceil(x2)), min(height, math.ceil(y2)))
    if x1 >= x2 or y1 >= y2 or clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        return None
    return clipped


def detections(call, size, *, allow_mock=False):
    if call.status != "real" and not (allow_mock and call.status == "mock"):
        return []
    found = []
    for raw in call.response["detections"]:
        if not isinstance(raw, dict):
            continue
        label, score = raw.get("label"), raw.get("score")
        if not isinstance(label, str) or label not in LABELS[call.service]:
            continue
        if type(score) not in (int, float) or not 0 <= score <= 1:
            continue
        box = clip_box(raw.get("box"), size)
        if box is not None:
            found.append(Prediction(box, label, score))
    return found


def crop_bounds(box, size, margin):
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * margin, (y2 - y1) * margin
    return clip_box((x1 - px, y1 - py, x2 + px, y2 + py), size)


def is_duplicate(a, b, threshold):
    if iou(a, b) < threshold:
        return False
    # Un fort recouvrement seul ne suffit pas, notamment pour deux objets en rangée.
    return all(
        abs((a[axis] + a[axis + 2]) - (b[axis] + b[axis + 2]))
        <= 0.2 * min(a[axis + 2] - a[axis], b[axis + 2] - b[axis])
        for axis in (0, 1)
    )


def add_proposals(proposals, call, size, config, min_score=0, *, rejections=None):
    for pred in sorted(detections(call, size), key=lambda p: (-p.score, p.box, p.label)):
        if pred.score < min_score:
            if rejections is not None:
                rejections.append(Rejection(pred, "proposal_score_below_threshold"))
            continue
        overlaps = [
            proposal for proposal in proposals
            if is_duplicate(proposal.anchor.box, pred.box, config.duplicate_iou)
        ]
        if overlaps:
            best = max(overlaps, key=lambda proposal: iou(proposal.anchor.box, pred.box))
            best.provenance.setdefault(call.service, pred)
            if rejections is not None:
                rejections.append(Rejection(pred, "duplicate_proposal", reference=best.anchor.box))
        else:
            proposals.append(Proposal(pred, {call.service: pred}))


def photo_order(box):
    return box[1], box[0], box[3], box[2]


def match_crop(predictions, crop_box, target, neighbors, config, *, rejections=None):
    """Reprojette les boîtes du crop et privilégie la proximité avant le score."""
    left, top, _, _ = crop_box
    matches = []
    # Les voisins sont comparés dans le même champ visible que la boîte prédite.
    crop_size = (crop_box[2] - left, crop_box[3] - top)
    relative_neighbors = [
        clip_box((x1 - left, y1 - top, x2 - left, y2 - top), crop_size)
        for x1, y1, x2, y2 in neighbors
    ]
    for pred in predictions:
        x1, y1, x2, y2 = pred.box
        box = (x1 + left, y1 + top, x2 + left, y2 + top)
        overlap = iou(box, target)
        center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        original = Prediction(box, pred.label, pred.score)
        rival = None
        if not (target[0] <= center_x < target[2] and target[1] <= center_y < target[3]):
            reason = "center_outside_target"
        elif overlap < config.match_iou:
            reason = "target_iou_below_threshold"
        else:
            rival = max((iou(pred.box, n) for n in relative_neighbors if n is not None), default=0)
            if overlap - rival > config.neighbor_margin:
                matches.append((overlap, original))
                continue
            reason = "closer_or_ambiguous_neighbor"
        if rejections is not None:
            rejections.append(Rejection(original, reason, overlap, rival))
    return matches


def skipped(reason):
    return Stage("skipped", reason)


def missing_stage(call, *, record=True):
    source = call if record else None
    if call.status == "mock":
        return Stage("mock", "Réponse fictive écartée.", call=source)
    return Stage("unavailable", call.error or "Service indisponible.", call=source)


def evaluate_crop_call(call, crop_box, target, neighbors, config, threshold):
    if call.status != "real":
        return missing_stage(call)
    left, top, right, bottom = crop_box
    candidates = detections(call, (right - left, bottom - top))
    rejections = []
    matches = match_crop(candidates, crop_box, target, neighbors, config, rejections=rejections)
    if not matches:
        reason = "Aucune détection attribuable à cet objet." if candidates else "Aucune détection."
        return Stage("missing", reason, call=call, rejections=tuple(rejections))
    qualified = [item for item in matches if item[1].score >= threshold(item[1].label)]
    best = max(qualified or matches, key=lambda item: (item[0], item[1].score, item[1].box))
    for item in matches:
        overlap, prediction = item
        if prediction.score < threshold(prediction.label):
            rejections.append(Rejection(prediction, "score_below_threshold", overlap))
        elif item is not best:
            rejections.append(Rejection(prediction, "lower_rank", overlap))
    if not qualified:
        return Stage("low", "Score inférieur au seuil de cette étape.", best[1], call, tuple(rejections))
    return Stage("accepted", "Détection associée à l’objet.", best[1], call, tuple(rejections))


def crop_stage(service, payload, obj, neighbors, config, predict, threshold):
    return evaluate_crop_call(predict(service, payload), obj.crop_box, obj.box, neighbors, config, threshold)


def route_object(obj, image, proposal, initial, neighbors, config, predict):
    stages = obj.stages
    category_threshold = {"organique": config.organic_score, "recyclable": config.recyclable_score}
    first = proposal.provenance.get(RECYCLE)
    if initial.status != "real":
        stages[RECYCLE] = missing_stage(initial, record=False)
    elif first is None:
        stages[RECYCLE] = Stage("missing", "Objet ajouté par la localisation assistée.")
    elif first.score < category_threshold[first.label]:
        stages[RECYCLE] = Stage("low", "Catégorie initiale à vérifier.", first)
    else:
        stages[RECYCLE] = Stage("accepted", "Catégorie issue de la photo complète.", first)

    if stages[RECYCLE].status == "accepted" and first.label == "organique":
        stages[MATERIAL] = skipped("Catégorie organique retenue.")
        stages[BOTTLE] = skipped("Catégorie organique retenue.")
        return obj.decide("organique", "confirmed", "Routage direct vers le bac marron.", score=first.score)

    payload = encode_image(image.crop(obj.crop_box))
    checked = None
    if stages[RECYCLE].status == "low":
        check = (crop_stage(RECYCLE, payload, obj, neighbors, config, predict, category_threshold.__getitem__)
                 if config.recheck_category else skipped("Seconde lecture désactivée."))
        stages["recheck"] = check
        if check.status == "accepted":
            checked = check.prediction

    material = crop_stage(MATERIAL, payload, obj, neighbors, config, predict, lambda _: config.material_score)
    stages[MATERIAL] = material
    initial_recyclable = stages[RECYCLE].status == "accepted" and first.label == "recyclable"
    if material.status != "accepted":
        category = first if initial_recyclable else checked
        recyclable = category is not None and category.label == "recyclable"
        if material.status in {"unavailable", "mock"}:
            if recyclable:
                threshold = max(config.bottle_score, config.bottle_fallback_score)
                bottle = crop_stage(BOTTLE, payload, obj, neighbors, config, predict, lambda _: threshold)
                stages[BOTTLE] = bottle
                if bottle.status == "accepted":
                    reason = "Sous-type proposé sans vérification du matériau. Bac indéterminé."
                    stages[BOTTLE] = replace(bottle, status="provisional", reason=reason)
                    return obj.decide("recyclable", "uncertain", reason, score=category.score, assign_bin=False)
                return obj.decide("recyclable", "uncertain",
                                  "Matériau indisponible et aucun contenant fiable. Bac indéterminé.",
                                  score=category.score, assign_bin=False)
            stages[BOTTLE] = Stage("blocked", "Matériau indisponible et catégorie recyclable non établie.")
        else:
            stages[BOTTLE] = skipped("Aucun matériau suffisamment étayé pour chercher un contenant.")
        if recyclable:
            return obj.decide("recyclable", "fallback", "Catégorie recyclable conservée. Bac jaune générique.",
                              score=category.score)
        if checked is not None and checked.label == "organique":
            return obj.decide("organique", "fallback", "Catégorie retenue sur le recadrage seul.", score=checked.score)
        return obj.decide(None, "uncertain", "Catégorie et matériau insuffisamment étayés.")

    if checked is not None and checked.label == "organique":
        stages[BOTTLE] = skipped("Désaccord entre la catégorie sur le recadrage et le matériau.")
        return obj.decide(None, "uncertain", "Le recadrage indique organique et le matériau indique recyclable.")

    label = material.prediction.label
    status = "confirmed" if initial_recyclable else "fallback"
    if label in {"carton", "papier"}:
        stages[BOTTLE] = skipped("Le papier et le carton vont directement au bac jaune.")
        return obj.decide(label, status, "Bac attribué selon le matériau du recadrage.", score=material.prediction.score)

    bottle = crop_stage(BOTTLE, payload, obj, neighbors, config, predict, lambda _: config.bottle_score)
    stages[BOTTLE] = bottle
    if bottle.status == "accepted":
        subtype = bottle.prediction.label
        if BOTTLE_MATERIAL[subtype] == label:
            return obj.decide(subtype, status, "Sous-type compatible avec le matériau.", score=bottle.prediction.score)
        reason = f"Sous-type {subtype} incompatible avec le matériau {label}."
        rejection = Rejection(bottle.prediction, "material_conflict")
        stages[BOTTLE] = replace(bottle, status="conflict", reason=reason, rejections=(*bottle.rejections, rejection))
        return obj.decide(label, "fallback", f"{reason} Matériau conservé.", score=material.prediction.score)
    if bottle.status in {"unavailable", "mock", "low"}:
        status = "fallback"
    return obj.decide(label, status, "Matériau conservé sans sous-type de contenant.", score=material.prediction.score)


def analyze_cascade(image, *, localization="strict", config=None, predict=predict_service):
    """localization: strict, on_empty (secours) ou assisted (recherche systématique)."""
    if localization not in {"strict", "on_empty", "assisted"}:
        raise ValueError(f"Mode de localisation inconnu : {localization}")
    config = config or CascadeConfig()
    start = perf_counter()
    image.load()
    payload = encode_image(image)
    initial = predict(RECYCLE, payload)
    image_calls = [initial]
    proposals = []
    add_proposals(proposals, initial, image.size, config)
    if localization == "assisted" or (localization == "on_empty" and not proposals):
        extra_calls = call_parallel((MATERIAL, BOTTLE), payload, predict)
        image_calls.extend(extra_calls)
        for call in extra_calls:
            add_proposals(proposals, call, image.size, config, config.supplemental_score)

    proposals.sort(key=lambda p: photo_order(p.anchor.box))
    boxes = [p.anchor.box for p in proposals]

    def analyze_one(item):
        index, proposal = item
        box = proposal.anchor.box
        obj = ObjectResult(index + 1, box, crop_bounds(box, image.size, config.crop_margin),
                           proposal.provenance)
        neighbors = boxes[:index] + boxes[index + 1:]
        return route_object(obj, image, proposal, initial, neighbors, config, predict)

    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        objects = list(pool.map(analyze_one, enumerate(proposals)))
    return Analysis(objects, image_calls, (perf_counter() - start) * 1000)


def analyze_classic(image, *, predict=predict_service):
    """Conserve la fusion classique et identifie explicitement la démonstration fictive."""
    start = perf_counter()
    calls = call_parallel(SERVICES, encode_image(image), predict)
    responses = [
        {**call.response, "detections": [vars(p) for p in detections(call, image.size, allow_mock=True)]}
        for call in calls if call.response is not None
    ]
    demo = bool(responses) and all(call.status != "real" for call in calls)
    objects = []
    for index, fused in enumerate(sorted(fuse(responses), key=lambda item: photo_order(item["box"])), 1):
        box = tuple(fused["box"])
        obj = ObjectResult(index, box, box, {})
        for call in calls:
            vote = fused["votes"].get(call.service)
            if vote:
                obj.stages[call.service] = Stage("mock" if demo else "accepted", "Vote de la fusion.",
                                                 Prediction(box, *vote))
            elif call.status == "real":
                obj.stages[call.service] = Stage("missing", "Aucun vote associé.")
            else:
                obj.stages[call.service] = missing_stage(call, record=False)
        objects.append(obj.decide(fused["label"], "demo" if demo else "classic",
                                  f"Vote retenu : {fused['decided_by']}.", score=fused["score"]))
    return Analysis(objects, calls, (perf_counter() - start) * 1000, demo)

"""Modèle commun aux 3 détecteurs : Faster R-CNN MobileNetV3 (torchvision).

Utilisé à la fois par l'entraînement (training/) et par les microservices (services/).
"""
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

ARCH = "fasterrcnn_mobilenet_v3"


def build_model(num_classes, pretrained=True):
    """Crée le détecteur.

    num_classes = nombre de NOS classes (sans le fond).
    On part des poids COCO, puis on remplace la dernière couche (la "tête")
    par une nouvelle qui prédit num_classes + 1 (le +1 = classe 0 = fond).
    """
    if pretrained:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT")
    else:
        # Pour recharger un model.pth : aucun téléchargement de poids nécessaire.
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model


def save_checkpoint(model, classes, path, epoch=None, metrics=None):
    """Sauvegarde le modèle ET la liste des classes (pour que l'API sache les noms)."""
    torch.save(
        {
            "arch": ARCH,
            "classes": list(classes),
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "metrics": metrics or {},
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    """Recharge un model.pth sauvegardé par save_checkpoint. Renvoie (model, classes)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, classes


def postprocess(output, conf_threshold=0.5, nms_iou=0.5):
    """Seuil de confiance + NMS "toutes classes" : une seule boîte par objet.

    output = dictionnaire renvoyé par le modèle pour UNE image
             {"boxes": Tensor[N,4], "labels": Tensor[N], "scores": Tensor[N]}
    """
    boxes, labels, scores = output["boxes"], output["labels"], output["scores"]
    keep = (scores >= conf_threshold) & (boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)
    boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
    keep = torchvision.ops.nms(boxes, scores, nms_iou)
    return boxes[keep], labels[keep], scores[keep]


@torch.no_grad()
def predict(model, classes, pil_image, conf_threshold=0.5, nms_iou=0.5, device="cpu"):
    """Image PIL -> liste de détections au format du contrat JSON."""
    tensor = to_tensor(pil_image.convert("RGB")).to(device)
    output = model([tensor])[0]
    boxes, labels, scores = postprocess(output, conf_threshold, nms_iou)
    detections = []
    for box, label, score in zip(boxes.tolist(), labels.tolist(), scores.tolist()):
        detections.append(
            {
                "box": [round(v) for v in box],  # [x1, y1, x2, y2] en pixels
                "label": classes[label - 1],  # label 0 = fond, donc décalage de 1
                "score": round(score, 3),
            }
        )
    return detections

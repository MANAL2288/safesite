"""Fonctions partagées par les deux détecteurs (Personne B).

Les deux détecteurs passent par le même chemin :
  images du split -> détections brutes (avant NMS) -> NMS -> métriques.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms

from src.common import CLASSES, FRCNN_IDS, ROOT, load_config

# Scores et nombre de boîtes conservés AVANT NMS (contrat n°4)
RAW_CONF = 0.01
RAW_MAX_DET = 3000
# Une image de SHWD peut contenir 162 têtes : la limite par défaut (100) ne suffit pas
MAX_DET = 300


def check_split(split, final):
    if split == "test" and not final:
        raise SystemExit("Le test est gelé (ENF5) : utiliser --final, en semaine 5 seulement, une seule fois.")


def load_gt(split):
    """Liste des images du split, produite par `src.data.prepare --steps export`."""
    cfg = load_config()
    path = (ROOT / cfg["paths"]["clean_dir"]).parent / "torchvision" / f"{split}.json"
    if not path.exists():
        raise SystemExit(f"{path} introuvable : lancer `python -m src.data.prepare --steps parse clean export`.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["images"]


def images_dir():
    return ROOT / load_config()["paths"]["images_dir"]


def subsample(records, n, seed):
    """Sous-échantillon reproductible, identique pour YOLO et Faster R-CNN."""
    if not n or n >= len(records):
        return records
    idx = np.random.default_rng(seed).choice(len(records), size=n, replace=False)
    return [records[i] for i in sorted(idx)]


def nms_per_class(dets, iou=0.5, conf=0.0, max_det=MAX_DET):
    """NMS classe par classe sur une liste de {box, cls, score}."""
    dets = [d for d in dets if d["score"] >= conf]
    if not dets:
        return []
    boxes = torch.tensor([d["box"] for d in dets], dtype=torch.float32)
    scores = torch.tensor([d["score"] for d in dets], dtype=torch.float32)
    labels = torch.tensor([CLASSES.index(d["cls"]) for d in dets])
    keep = batched_nms(boxes, scores, labels, iou)[:max_det]
    return [dets[i] for i in keep.tolist()]


def to_dets(boxes, scores, class_idx):
    """Tenseurs -> format d'équipe. class_idx : 0 = helmet, 1 = no_helmet."""
    return [{"box": [round(v, 1) for v in b], "cls": CLASSES[c], "score": round(s, 4)}
            for b, s, c in zip(boxes.tolist(), scores.tolist(), class_idx.tolist())]


def gt_tensors(record):
    inv = {v: CLASSES.index(k) for k, v in FRCNN_IDS.items()}
    return {"boxes": torch.tensor(record["boxes"], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([inv[l] for l in record["labels"]], dtype=torch.long)}


def pred_tensors(dets):
    return {"boxes": torch.tensor([d["box"] for d in dets], dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor([d["score"] for d in dets], dtype=torch.float32),
            "labels": torch.tensor([CLASSES.index(d["cls"]) for d in dets], dtype=torch.long)}


def compute_map(preds, targets):
    """mAP torchmetrics. Le backend faster_coco_eval est nécessaire : avec pycocotools,
    la mAP vaut -1 dès que la limite de détections n'est pas 100."""
    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True,
                                  max_detection_thresholds=[1, 10, MAX_DET],
                                  backend="faster_coco_eval")
    metric.warn_on_many_detections = False
    metric.update(preds, targets)
    r = metric.compute()
    out = {"map50": float(r["map_50"]), "map50_95": float(r["map"])}
    for c, v in zip(np.atleast_1d(r["classes"].numpy()), np.atleast_1d(r["map_per_class"].numpy())):
        out[f"map50_95_{CLASSES[int(c)]}"] = float(v)
    return {k: round(v, 4) for k, v in out.items()}


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)

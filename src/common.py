"""Contrats partagés par toute l'équipe : classes, format des sorties, graines.

Ne pas modifier sans prévenir toute l'équipe.
"""
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

# --- Contrat n°3 : classes -------------------------------------------------
CLASSES = ["helmet", "no_helmet"]

# YOLO / classification : indices à partir de 0
YOLO_IDS = {"helmet": 0, "no_helmet": 1}

# torchvision Faster R-CNN : 0 est réservé au fond (background)
FRCNN_IDS = {"helmet": 1, "no_helmet": 2}

# Noms rencontrés dans les XML de SHWD -> nom canonique
# (à compléter par A après l'analyse des annotations)
RAW_NAME_MAP = {
    "hat": "helmet",
    "helmet": "helmet",
    "person": "no_helmet",
    "head": "no_helmet",
}

# --- Contrat n°4 : format des sorties de détection -------------------------
# Par image : liste de dicts {"box": [x1, y1, x2, y2] (pixels, float),
#                             "cls": "helmet" | "no_helmet",
#                             "score": float}
# Fichier : results/detections/<detecteur>_<split>.json
#           -> {"<nom_image>": [ {box, cls, score}, ... ], ...}


def load_config(path=ROOT / "configs" / "config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --- Contrat n°5 : graines -------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

# SafeSite — Détection du port du casque sur chantier

Projet d'ingénierie — Vision par ordinateur avancée avec réseaux de neurones profonds (2026–2027).

Le système détecte, sur des images de caméras de chantier, les têtes avec et sans casque, et déclenche une alerte s'il y a au moins une personne sans casque.

## Équipe

| Rôle | Responsable | Périmètre |
|---|---|---|
| A | _à compléter_ | Données (EF1), baseline classique, classification pré-entraînée |
| B | _à compléter_ | Détection (EF3) : YOLO et Faster R-CNN, vitesse, robustesse |
| C | _à compléter_ | CNN depuis zéro, IoU/NMS, sortie JSON (EF4), démonstrateur (EF5) |

## Installation

```bash
git clone <url-du-depot>
cd safesite
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Placer le jeu SHWD dans `data/raw/SHWD/` :

```
data/raw/SHWD/
├── JPEGImages/
└── Annotations/
```

## Structure

```
safesite/
├── data/            (non versionné)
├── splits/          train.txt, val.txt, test.txt   <- A
├── src/
│   ├── common.py    contrats partagés (classes, format, graines)
│   ├── data/        parsing, conversions, crops    <- A
│   ├── classif/     scratch, pretrained, eval      <- C et A
│   ├── detect/      yolo, frcnn, eval              <- B
│   ├── postproc/    iou.py, nms.py, to_json.py     <- C
│   └── demo.py                                     <- C
├── configs/         config.yaml (graines, chemins, hyperparamètres)
├── weights/
├── results/         csv, courbes, matrices
└── requirements.txt
```

## Contrats de l'équipe

1. **Un seul découpage**, créé par A dans `splits/`, jamais modifié ensuite.
2. **Classes** : `helmet`, `no_helmet`. Indices YOLO et classification : 0 et 1. Indices Faster R-CNN : 1 et 2 (0 = fond). Voir `src/common.py`.
3. **Sorties de détection** : par image, liste de `{"box": [x1, y1, x2, y2], "cls": ..., "score": ...}` en pixels, avant NMS, dans `results/detections/<detecteur>_<split>.json`.
4. **Graine unique** : `seed` dans `configs/config.yaml`, appliquée avec `set_seed()`.
5. **Test** : personne n'y touche avant la semaine 5. Un seul script d'évaluation finale, lancé une seule fois.
6. **Mêmes métriques** pour les deux détecteurs (torchmetrics `MeanAveragePrecision`) et pour les deux classifieurs (`src/classif/eval.py`).

## Matériel et versions

_À compléter : GPU utilisé (Colab / Kaggle), version de Python, sortie de `pip freeze`._

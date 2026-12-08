# SafeSite — Détection du port du casque sur chantier

Projet d'ingénierie — Vision par ordinateur avancée avec réseaux de neurones profonds (2026–2027).

Le système détecte, sur des images de caméras de chantier, les têtes avec et sans casque, et déclenche une alerte s'il y a au moins une personne sans casque.

## Équipe

| Rôle | Responsable | Périmètre |
|---|---|---|
| A | Manal (MANAL2288) | Données (EF1), baseline classique, classification pré-entraînée |
| B | _à compléter_ | Détection (EF3) : YOLO et Faster R-CNN, vitesse, robustesse |
| C | _à compléter_ | CNN depuis zéro, IoU/NMS, sortie JSON (EF4), démonstrateur (EF5) |

## Installation

```bash
git clone https://github.com/MANAL2288/safesite.git
cd safesite
pip install -r requirements.txt
```

### Jeu de données SHWD

1. Télécharger `VOC2028.zip` (lien GoogleDrive de la page officielle : https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset).
2. L'extraire dans `data/raw/` puis renommer le dossier en `SHWD` :

```cmd
tar -xf chemin\vers\VOC2028.zip -C data\raw
ren data\raw\VOC2028 SHWD
```

Structure attendue :

```
data/raw/SHWD/
├── Annotations/   7 581 fichiers XML (Pascal VOC)
├── ImageSets/     (non utilisé)
└── JPEGImages/    7 581 images (.jpg et 13 .JPG)
```

## Préparation des données (EF1) — Personne A

Script : `src/data/prepare.py`. Il enchaîne 6 étapes, que l'on peut lancer toutes ensemble ou une par une.

```cmd
python -m src.data.prepare                          # toutes les étapes
python -m src.data.prepare --steps parse clean eda  # seulement certaines étapes
```

| Étape | Rôle | Fichiers produits |
|---|---|---|
| `parse` | Lit les XML et vérifie chaque image (présence, taille réelle, lisibilité) | `results/data/boxes_raw.csv` (1 ligne par tête), `results/data/images_raw.csv` (1 ligne par image) |
| `clean` | Contrôle qualité : corrige ou supprime les annotations erronées, renomme les classes (`hat` → `helmet`, `person` → `no_helmet`) | `data/clean/boxes_clean.csv`, `results/data/anomalies_report.csv`, `results/data/anomalies_summary.csv` |
| `eda` | Analyse exploratoire : répartition des classes, taille des têtes, densité, origine des images | `results/data/eda_*.png`, `results/data/eda_stats.json` |
| `split` | Découpage 70/15/15 par image, stratifié sur la présence de casque, quasi-doublons (hash perceptuel) gardés dans le même ensemble. **Gelé** : n'est jamais recalculé s'il existe déjà | `splits/train.txt`, `val.txt`, `test.txt`, `split_stats.csv`, `results/data/near_duplicates.csv` |
| `export` | Conversion pour la détection | `data/yolo/` (+ `data.yaml`), `data/torchvision/{train,val,test}.json` |
| `crops` | Vignettes de têtes pour la classification (carré + marge 15 %, 64×64, têtes < 8 px ignorées) | `data/crops/{train,val,test}/{helmet,no_helmet}/*.png`, `data/crops/crops_index.csv` |

Les paramètres (graine, proportions du découpage, taille des vignettes, seuils de nettoyage) sont dans `configs/config.yaml`.

### Pour B et C : régénérer les données avec le découpage commun

Le dossier `data/` n'est pas versionné (trop lourd). Après avoir placé SHWD dans `data/raw/SHWD/` :

```cmd
git pull
python -m src.data.prepare --steps parse clean export crops
```

⚠️ **Ne pas lancer l'étape `split`** : le découpage de l'équipe est dans `splits/` et le script le réutilise tel quel.

| Qui | Données à utiliser |
|---|---|
| B (YOLO) | `data/yolo/data.yaml` |
| B (Faster R-CNN) | `data/torchvision/train.json`, `val.json` |
| A et C (classification) | `data/crops/` |

### Formats

| | Classe `helmet` | Classe `no_helmet` | Boîte |
|---|---|---|---|
| XML d'origine | `hat` | `person` | `xmin, ymin, xmax, ymax` en pixels |
| `boxes_clean.csv` | `helmet` | `no_helmet` | `x1, y1, x2, y2` en pixels |
| YOLO (`.txt`) | `0` | `1` | `x_centre y_centre largeur hauteur`, normalisés entre 0 et 1 |
| Faster R-CNN (`.json`) | `1` | `2` | `[x1, y1, x2, y2]` en pixels (0 = fond) |
| Vignettes | dossier `helmet/` | dossier `no_helmet/` | — (image 64×64) |

### Résultats obtenus

- **Données** : 7 581 images, 120 561 annotations brutes → **120 553** après nettoyage (111 512 `no_helmet`, 9 041 `helmet`, soit un ratio d'environ **12 pour 1**).
- **Anomalies** : 3 annotations de classe `dog` (hors sujet) et 5 boîtes de moins de 4 px supprimées ; aucune image retirée, aucun doublon ni boîte hors image.
- **Origine des images** : 2 341 `PartB_*` et 1 999 `PartA_*` (scènes de salle de classe issues de SCUT-HEAD, uniquement des têtes sans casque), 1 633 `part*` et 1 608 à nom numérique. Risque de biais de domaine documenté.
- **Découpage** : 2 057 fusions de quasi-doublons (5 524 groupes) ; train 5 308 / val 1 137 / test 1 136 images ; images avec casque 2 253 / 483 / 482.
- **Vignettes** : 119 989 (564 têtes < 8 px ignorées) — train 6 106 `helmet` / 81 252 `no_helmet`, val 1 406 / 14 322, test 1 396 / 15 507.

## Baseline classique sans apprentissage (chapitre 1) — Personne A

Script : `src/classif/baseline_hsv.py`, appliqué aux vignettes.

```cmd
python -m src.classif.baseline_hsv
```

**Règle** : dans la zone haute de la vignette (lignes 10–50 %, colonnes 20–80 %), on calcule la proportion de pixels de « couleur de casque » en HSV (rouge, orange, jaune, bleu, blanc). Si cette proportion est ≥ T, la tête est classée `helmet`, sinon `no_helmet`. Le seul paramètre, T, est choisi sur un échantillon stratifié de 30 000 vignettes de train (maximisation du F1 macro). La mesure est faite sur val ; le test n'est pas utilisé.

**Résultats sur val** (15 728 vignettes, T = 0,45) :

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| helmet | 0,496 | 0,723 | 0,588 | 1 406 |
| no_helmet | 0,971 | **0,928** | 0,949 | 14 322 |
| F1 macro | | | **0,769** | |

Matrice de confusion (lignes = vrai, colonnes = prédit) : helmet → 1 016 helmet / 390 no_helmet ; no_helmet → 1 033 helmet / 13 289 no_helmet.

**Interprétation**

- **Rappel « sans casque » de 0,928** : 1 033 têtes sans casque sur 14 322 seraient manquées, ce qui est inacceptable pour la priorité du client.
- **Précision « casque » de 0,50** : une prédiction « casque » sur deux est fausse.
- **L'accuracy (0,910) est trompeuse** : un classifieur répondant toujours `no_helmet` obtiendrait 0,911. Les métriques doivent donc être lues par classe.
- **Causes des erreurs** (voir `results/classif/baseline_hsv/erreurs_*.png`) : fonds blancs ou surexposés, murs et vêtements bleus, cheveux blonds, objets clairs et têtes floues sont pris pour des casques. La règle ne mesure que la couleur et ignore la forme du casque.
- **Conclusion** : une règle colorimétrique ne suffit pas. Le recours à un CNN, capable d'apprendre la forme et le contexte, est justifié.

## Structure

```
safesite/
├── data/            (non versionné)
├── splits/          train.txt, val.txt, test.txt   <- A
├── src/
│   ├── common.py    contrats partagés (classes, format, graines)
│   ├── data/        prepare.py                     <- A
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

| Partie | Matériel | Python |
|---|---|---|
| Préparation des données (A) | PC Windows 10, CPU | 3.13.7 |

_À compléter par chaque membre : GPU utilisé (Colab / Kaggle) et sortie de `pip freeze`._

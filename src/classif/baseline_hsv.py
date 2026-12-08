"""Baseline classique SANS apprentissage (chapitre 1) — Personne A.

Règle manuelle sur chaque vignette de tête :
  1. on regarde la zone haute de la vignette (là où se trouve le casque) ;
  2. on compte la proportion de pixels ayant une "couleur de casque"
     (jaune, orange, rouge, blanc, bleu) dans l'espace HSV ;
  3. si cette proportion >= seuil T  ->  "helmet", sinon "no_helmet".

Le seul paramètre, T, est choisi sur TRAIN (pas de modèle entraîné : on balaie
quelques valeurs de seuil). La baseline est ensuite MESURÉE SUR VAL.
Le test n'est jamais utilisé ici.

Utilisation (depuis la racine du dépôt) :
  python -m src.classif.baseline_hsv
  python -m src.classif.baseline_hsv --max-train 20000   # plus rapide
"""
import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from src.common import CLASSES, ROOT, load_config, set_seed

# Plages de couleurs en HSV au format PIL (H, S, V entre 0 et 255).
# (Équivalent OpenCV : H_pil = H_opencv * 255 / 180)
COLOR_RULES = {
    "rouge":  lambda h, s, v: ((h < 11) | (h > 241)) & (s > 100) & (v > 80),
    "orange": lambda h, s, v: (h >= 11) & (h < 28) & (s > 100) & (v > 100),
    "jaune":  lambda h, s, v: (h >= 28) & (h < 50) & (s > 100) & (v > 100),
    "bleu":   lambda h, s, v: (h >= 142) & (h < 184) & (s > 100) & (v > 60),
    "blanc":  lambda h, s, v: (s < 40) & (v > 200),
}

# Zone analysée dans la vignette (en fraction de la taille) :
# haut de la tête, sans les bords (la marge de 15 % contient souvent le fond).
TOP, BOTTOM, LEFT, RIGHT = 0.10, 0.50, 0.20, 0.80


def helmet_color_ratio(path):
    """Proportion de pixels 'couleur de casque' dans la zone haute de la vignette."""
    with Image.open(path) as im:
        hsv = np.asarray(im.convert("RGB").convert("HSV"), dtype=np.int16)
    H, W = hsv.shape[:2]
    zone = hsv[int(TOP * H):int(BOTTOM * H), int(LEFT * W):int(RIGHT * W)]
    h, s, v = zone[..., 0], zone[..., 1], zone[..., 2]
    mask = np.zeros(h.shape, dtype=bool)
    for rule in COLOR_RULES.values():
        mask |= rule(h, s, v)
    return float(mask.mean())


def compute_ratios(df, crops_dir, desc):
    return np.array([helmet_color_ratio(crops_dir / f) for f in tqdm(df.file, desc=desc)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=30000,
                    help="nombre max de vignettes train utilisées pour choisir le seuil")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    crops_dir = ROOT / cfg["paths"]["crops_dir"]
    out = ROOT / cfg["paths"]["results_dir"] / "classif" / "baseline_hsv"
    out.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(crops_dir / "crops_index.csv", dtype={"image_id": str})
    train = idx[idx.split == "train"]
    val = idx[idx.split == "val"]
    if len(train) > args.max_train:  # échantillon stratifié pour aller plus vite
        train = train.groupby("cls", group_keys=False).apply(
            lambda g: g.sample(frac=args.max_train / len(train), random_state=cfg["seed"]))

    # 1) Choix du seuil sur TRAIN
    r_train = compute_ratios(train, crops_dir, "train")
    y_train = (train.cls == "helmet").to_numpy().astype(int)
    thresholds = np.round(np.arange(0.01, 0.61, 0.01), 2)
    scores = [f1_score(y_train, (r_train >= t).astype(int), average="macro") for t in thresholds]
    best_t = float(thresholds[int(np.argmax(scores))])
    print(f"[baseline] seuil choisi sur train : T = {best_t} (F1 macro train = {max(scores):.3f})")

    # 2) Mesure sur VAL
    r_val = compute_ratios(val, crops_dir, "val")
    y_val = (val.cls == "helmet").to_numpy().astype(int)
    pred = (r_val >= best_t).astype(int)

    # Labels : 0 = helmet, 1 = no_helmet (contrat de l'équipe)
    y_true_lbl = np.where(y_val == 1, 0, 1)
    y_pred_lbl = np.where(pred == 1, 0, 1)
    report = classification_report(y_true_lbl, y_pred_lbl, labels=[0, 1], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true_lbl, y_pred_lbl, labels=[0, 1])
    print(classification_report(y_true_lbl, y_pred_lbl, labels=[0, 1], target_names=CLASSES,
                                digits=3, zero_division=0))
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) [helmet, no_helmet] :")
    print(cm)

    with open(out / "metrics_val.json", "w", encoding="utf-8") as f:
        json.dump({"methode": "ratio de pixels couleur de casque (HSV), zone haute de la vignette",
                   "zone": {"top": TOP, "bottom": BOTTOM, "left": LEFT, "right": RIGHT},
                   "couleurs": list(COLOR_RULES), "seuil": best_t,
                   "n_train_pour_seuil": int(len(train)), "n_val": int(len(val)),
                   "report_val": report, "confusion_matrix_val": cm.tolist()},
                  f, indent=2, ensure_ascii=False)

    # 3) Figures : courbe du seuil, matrice de confusion, exemples d'erreurs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, scores)
    plt.axvline(best_t, ls="--", color="gray")
    plt.xlabel("seuil T (proportion de pixels couleur de casque)")
    plt.ylabel("F1 macro (train)")
    plt.title("Choix du seuil de la baseline HSV")
    plt.tight_layout()
    plt.savefig(out / "choix_seuil.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("prédit")
    ax.set_ylabel("vrai")
    ax.set_title("Baseline HSV — val")
    plt.tight_layout()
    plt.savefig(out / "confusion_val.png", dpi=120)
    plt.close()

    val = val.assign(ratio=r_val, pred=np.where(pred == 1, "helmet", "no_helmet"))
    for name, mask in [("faux_negatifs_sans_casque_rates", (val.cls == "no_helmet") & (val.pred == "helmet")),
                       ("casques_rates", (val.cls == "helmet") & (val.pred == "no_helmet"))]:
        ex = val[mask].sample(min(16, int(mask.sum())), random_state=cfg["seed"]) if mask.any() else val[mask]
        if len(ex) == 0:
            continue
        fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
        for a in axes.flat:
            a.axis("off")
        for a, r in zip(axes.flat, ex.itertuples()):
            a.imshow(Image.open(crops_dir / r.file))
            a.set_title(f"{r.ratio:.2f}", fontsize=8)
        plt.suptitle(f"{name} (titre = proportion de pixels couleur de casque, seuil {best_t})")
        plt.tight_layout()
        plt.savefig(out / f"erreurs_{name}.png", dpi=100)
        plt.close()

    print(f"[baseline] résultats -> {out}")


if __name__ == "__main__":
    main()

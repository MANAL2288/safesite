"""Évaluation commune de la classification (Personnes A et C).

Les DEUX classifieurs (CNN depuis zéro et modèle pré-entraîné) utilisent ces
mêmes fonctions, pour que la comparaison soit équitable (même protocole, EF2).

Convention des labels (contrat de l'équipe) : 0 = helmet, 1 = no_helmet.

Utilisation dans un script d'entraînement :
    from src.classif.eval import compute_metrics, save_metrics
    m = compute_metrics(y_true, y_pred)
    save_metrics(m, "results/classif/mon_modele", "val")

En ligne de commande, à partir d'un CSV de prédictions (colonnes y_true, y_pred) :
    python -m src.classif.eval --pred results/classif/mon_modele/predictions_val.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from src.common import CLASSES

LABELS = [0, 1]  # 0 = helmet, 1 = no_helmet


def compute_metrics(y_true, y_pred):
    """Métriques par classe + globales. y_true / y_pred : listes ou tableaux de 0/1."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    rep = classification_report(y_true, y_pred, labels=LABELS, target_names=CLASSES,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "n": int(len(y_true)),
        "par_classe": {c: {"precision": round(rep[c]["precision"], 4),
                           "recall": round(rep[c]["recall"], 4),
                           "f1": round(rep[c]["f1-score"], 4),
                           "support": int(rep[c]["support"])} for c in CLASSES},
        "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
        # métrique prioritaire du client
        "recall_no_helmet": round(rep["no_helmet"]["recall"], 4),
        "confusion_matrix": cm.tolist(),  # lignes = vrai, colonnes = prédit, ordre [helmet, no_helmet]
    }


def print_metrics(m, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'classe':<10} {'précision':>10} {'rappel':>8} {'F1':>8} {'support':>8}")
    for c in CLASSES:
        d = m["par_classe"][c]
        print(f"{c:<10} {d['precision']:>10.3f} {d['recall']:>8.3f} {d['f1']:>8.3f} {d['support']:>8}")
    print(f"F1 macro = {m['f1_macro']:.3f} | rappel no_helmet = {m['recall_no_helmet']:.3f} | "
          f"accuracy = {m['accuracy']:.3f} | accuracy équilibrée = {m['balanced_accuracy']:.3f}")
    cm = m["confusion_matrix"]
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) [helmet, no_helmet] :")
    print(f"  helmet    {cm[0][0]:>7} {cm[0][1]:>7}")
    print(f"  no_helmet {cm[1][0]:>7} {cm[1][1]:>7}")


def plot_confusion(m, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(m["confusion_matrix"])
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({100 * norm[i, j]:.1f} %)", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("prédit")
    ax.set_ylabel("vrai")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_metrics(m, out_dir, split_name, title=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"metrics_{split_name}.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    plot_confusion(m, out_dir / f"confusion_{split_name}.png", title or f"Matrice de confusion — {split_name}")


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="CSV avec les colonnes y_true et y_pred (0/1)")
    args = ap.parse_args()
    df = pd.read_csv(args.pred)
    m = compute_metrics(df.y_true, df.y_pred)
    print_metrics(m, Path(args.pred).name)


if __name__ == "__main__":
    main()

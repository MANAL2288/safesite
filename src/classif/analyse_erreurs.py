"""Analyse des erreurs de ResNet-18 sur VAL (section 6 du rapport + ENF4).

Utilisation :  python -m src.classif.analyse_erreurs
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

RUN = "results/classif/resnet18/FINAL_resnet18"   # dossier du modèle analysé
CROPS = "data/crops"

# 1. Vignettes de val + réponses du modèle (même ordre de lignes)
val = pd.read_csv(f"{CROPS}/crops_index.csv", dtype={"image_id": str})
val = val[val.split == "val"].reset_index(drop=True)
pred = pd.read_csv(f"{RUN}/predictions_val.csv")
val["pred"] = pred.y_pred.map({0: "helmet", 1: "no_helmet"})
val["erreur"] = val.pred != val.cls

# 2. Deux colonnes pour l'ENF4 : origine de l'image et taille de la tête
val["source"] = np.where(val.image_id.str.startswith("Part"), "salle de classe", "chantier")
taille = np.sqrt(val.head_w * val.head_h)
val["taille"] = pd.cut(taille, [0, 16, 32, 64, 9999], labels=["<16 px", "16-32 px", "32-64 px", ">=64 px"])

# 3. Taux d'erreur (%) par classe, selon la source puis selon la taille
for col in ["source", "taille"]:
    tab = val.groupby([col, "cls"], observed=True).erreur.agg(nombre="size", erreurs="sum")
    tab["taux_erreur_%"] = (100 * tab.erreurs / tab.nombre).round(2)
    print(f"\n--- Erreurs par {col} ---\n{tab}")
    tab.to_csv(f"{RUN}/erreurs_par_{col}.csv")

# 4. Grille d'exemples : les personnes SANS casque prises pour « casque » (erreur grave)
rates = val[val.erreur & (val.cls == "no_helmet")]
print(f"\n{len(rates)} personnes sans casque ratées sur {(val.cls == 'no_helmet').sum()}")
ex = rates.sample(min(32, len(rates)), random_state=42)
fig, axes = plt.subplots(4, 8, figsize=(16, 9))
for ax in axes.flat:
    ax.axis("off")
for ax, r in zip(axes.flat, ex.itertuples()):
    ax.imshow(Image.open(f"{CROPS}/{r.file}"))
    ax.set_title(f"{r.image_id}\n{r.taille}", fontsize=7)
plt.suptitle("Sans casque prédits « casque » (titre : image d'origine, taille de la tête)")
plt.tight_layout()
plt.savefig(f"{RUN}/erreurs_sans_casque_rates.png", dpi=110)
rates.to_csv(f"{RUN}/erreurs_sans_casque_rates.csv", index=False)
print(f"[ok] résultats dans {RUN}")

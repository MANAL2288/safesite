"""Préparation des données SafeSite (Personne A — EF1).

Étapes (dans l'ordre) :
  parse   : lecture des XML Pascal VOC        -> results/data/boxes_raw.csv
  clean   : contrôle qualité + corrections    -> data/clean/boxes_clean.csv
                                                 results/data/anomalies_report.csv / anomalies_summary.csv
  eda     : analyse exploratoire              -> results/data/eda_*.png, eda_stats.json
  split   : découpage groupé (quasi-doublons) et stratifié, GELÉ
                                              -> splits/train.txt, val.txt, test.txt, split_stats.csv
  export  : formats pour la détection         -> data/yolo/ (YOLO + data.yaml)
                                                 data/torchvision/{train,val,test}.json
  crops   : vignettes de classification       -> data/crops/{split}/{classe}/*.png + crops_index.csv

Utilisation (depuis la racine du dépôt) :
  python -m src.data.prepare                  # toutes les étapes
  python -m src.data.prepare --steps parse clean eda
  python -m src.data.prepare --steps split --force-split   # refaire le split (à éviter !)
"""
import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.common import CLASSES, FRCNN_IDS, RAW_NAME_MAP, ROOT, YOLO_IDS, load_config, set_seed

def rcsv(path):
    return pd.read_csv(path)


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def p(cfg_path):
    """Chemin relatif à la racine du dépôt."""
    return (ROOT / cfg_path).resolve()


def find_image(images_dir, stem, filename_hint=None):
    if filename_hint:
        cand = images_dir / filename_hint
        if cand.exists():
            return cand
    for ext in IMG_EXTS + tuple(e.upper() for e in IMG_EXTS):
        cand = images_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def box_iou_matrix(a, b):
    """IoU entre deux ensembles de boîtes [x1, y1, x2, y2] (numpy)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


# ---------------------------------------------------------------------------
# 1. PARSE
# ---------------------------------------------------------------------------
def step_parse(cfg):
    ann_dir = p(cfg["paths"]["annotations_dir"])
    img_dir = p(cfg["paths"]["images_dir"])
    out_dir = p(cfg["paths"]["results_dir"]) / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(ann_dir.glob("*.xml"))
    print(f"[parse] {len(xml_files)} fichiers XML dans {ann_dir}")

    box_rows, img_rows = [], []
    for xf in tqdm(xml_files, desc="parse"):
        stem = xf.stem
        rec = {"image_id": stem, "xml": xf.name, "image_file": None,
               "xml_w": None, "xml_h": None, "real_w": None, "real_h": None,
               "status": "ok", "n_objects_raw": 0}
        try:
            root = ET.parse(xf).getroot()
        except ET.ParseError as e:
            rec["status"] = f"xml_illisible: {e}"
            img_rows.append(rec)
            continue

        fname = (root.findtext("filename") or "").strip() or None
        size = root.find("size")
        if size is not None:
            try:
                rec["xml_w"] = int(float(size.findtext("width") or 0))
                rec["xml_h"] = int(float(size.findtext("height") or 0))
            except ValueError:
                pass

        img_path = find_image(img_dir, stem, fname)
        if img_path is None:
            rec["status"] = "image_manquante"
        else:
            rec["image_file"] = img_path.name
            try:
                with Image.open(img_path) as im:
                    rec["real_w"], rec["real_h"] = im.size
                    im.verify()
            except Exception as e:  # image corrompue
                rec["status"] = f"image_corrompue: {type(e).__name__}"

        objs = root.findall("object")
        rec["n_objects_raw"] = len(objs)
        for k, obj in enumerate(objs):
            bb = obj.find("bndbox")
            row = {"image_id": stem, "obj_idx": k,
                   "raw_name": obj.findtext("name") or "",
                   "difficult": int(float(obj.findtext("difficult") or 0)),
                   "xmin": None, "ymin": None, "xmax": None, "ymax": None}
            if bb is not None:
                for c in ("xmin", "ymin", "xmax", "ymax"):
                    try:
                        row[c] = float(bb.findtext(c))
                    except (TypeError, ValueError):
                        row[c] = None
            box_rows.append(row)
        img_rows.append(rec)

    # Images sans XML
    xml_stems = {x.stem for x in xml_files}
    orphan_imgs = [f for f in img_dir.iterdir()
                   if f.suffix.lower() in IMG_EXTS and f.stem not in xml_stems] if img_dir.exists() else []
    for f in orphan_imgs:
        img_rows.append({"image_id": f.stem, "xml": None, "image_file": f.name,
                         "xml_w": None, "xml_h": None, "real_w": None, "real_h": None,
                         "status": "xml_manquant", "n_objects_raw": 0})

    pd.DataFrame(box_rows).to_csv(out_dir / "boxes_raw.csv", index=False)
    pd.DataFrame(img_rows).to_csv(out_dir / "images_raw.csv", index=False)
    print(f"[parse] {len(box_rows)} objets, {len(img_rows)} images "
          f"(dont {len(orphan_imgs)} sans XML) -> {out_dir}")


# ---------------------------------------------------------------------------
# 2. CLEAN
# ---------------------------------------------------------------------------
def step_clean(cfg):
    res_dir = p(cfg["paths"]["results_dir"]) / "data"
    clean_dir = p(cfg["paths"]["clean_dir"])
    clean_dir.mkdir(parents=True, exist_ok=True)
    min_size = cfg["cleaning"]["min_box_size"]

    boxes = rcsv(res_dir / "boxes_raw.csv")
    imgs = rcsv(res_dir / "images_raw.csv")
    anomalies = []  # (niveau, type, image_id, obj_idx, détail, action)

    def log(level, typ, img, idx, detail, action):
        anomalies.append({"niveau": level, "type": typ, "image_id": img,
                          "obj_idx": idx, "detail": detail, "action": action})

    # --- Niveau image ---
    bad_imgs = set()
    for r in imgs.itertuples():
        if r.status != "ok":
            log("image", r.status.split(":")[0], r.image_id, None, r.status, "image retirée")
            bad_imgs.add(r.image_id)
            continue
        if (pd.notna(r.xml_w) and pd.notna(r.real_w) and r.xml_w > 0
                and (int(r.xml_w), int(r.xml_h)) != (int(r.real_w), int(r.real_h))):
            log("image", "taille_xml_incoherente", r.image_id, None,
                f"xml={int(r.xml_w)}x{int(r.xml_h)} reel={int(r.real_w)}x{int(r.real_h)}",
                "taille réelle utilisée")
        elif pd.isna(r.xml_w) or r.xml_w == 0:
            log("image", "taille_xml_absente", r.image_id, None, "", "taille réelle utilisée")
        if r.n_objects_raw == 0:
            log("image", "aucune_annotation", r.image_id, None, "",
                "gardée comme image négative (à vérifier visuellement)")

    ok_imgs = imgs[~imgs.image_id.isin(bad_imgs)].set_index("image_id")
    boxes = boxes[boxes.image_id.isin(ok_imgs.index)].copy()

    # --- Niveau boîte ---
    keep = []
    for r in boxes.itertuples():
        W, H = ok_imgs.at[r.image_id, "real_w"], ok_imgs.at[r.image_id, "real_h"]
        name = str(r.raw_name).strip().lower() if pd.notna(r.raw_name) else ""

        if name not in RAW_NAME_MAP:
            log("boite", "classe_inconnue", r.image_id, r.obj_idx, f"name='{r.raw_name}'", "boîte supprimée")
            continue
        cls = RAW_NAME_MAP[name]
        if name != str(r.raw_name):
            log("boite", "nom_classe_non_normalise", r.image_id, r.obj_idx,
                f"'{r.raw_name}' -> '{name}'", "nom corrigé")

        coords = [r.xmin, r.ymin, r.xmax, r.ymax]
        if any(pd.isna(c) for c in coords):
            log("boite", "coordonnees_manquantes", r.image_id, r.obj_idx, str(coords), "boîte supprimée")
            continue
        x1, y1, x2, y2 = coords
        if x1 > x2 or y1 > y2:
            log("boite", "boite_inversee", r.image_id, r.obj_idx, str(coords), "coordonnées échangées")
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
        if x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
            log("boite", "boite_hors_image", r.image_id, r.obj_idx,
                f"{coords} image={W}x{H}", "boîte supprimée")
            continue
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            log("boite", "boite_depasse_image", r.image_id, r.obj_idx,
                f"{coords} image={W}x{H}", "ramenée aux bords")
        if (cx2 - cx1) < min_size or (cy2 - cy1) < min_size:
            log("boite", "boite_trop_petite", r.image_id, r.obj_idx,
                f"{cx2 - cx1:.0f}x{cy2 - cy1:.0f} px (< {min_size})", "boîte supprimée")
            continue
        keep.append({"image_id": r.image_id, "obj_idx": r.obj_idx, "cls": cls,
                     "difficult": r.difficult, "x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2,
                     "img_w": W, "img_h": H})

    clean = pd.DataFrame(keep)

    # --- Doublons (même image) ---
    drop_idx = set()
    for img_id, g in clean.groupby("image_id"):
        if len(g) < 2:
            continue
        b = g[["x1", "y1", "x2", "y2"]].to_numpy()
        iou = box_iou_matrix(b, b)
        np.fill_diagonal(iou, 0)
        idxs, cls = g.index.to_numpy(), g.cls.to_numpy()
        for i, j in zip(*np.where(np.triu(iou) > 0)):
            if iou[i, j] < 0.95 or idxs[i] in drop_idx or idxs[j] in drop_idx:
                continue
            if cls[i] == cls[j]:
                log("boite", "doublon", img_id, int(g.obj_idx.iloc[j]),
                    f"IoU={iou[i, j]:.2f} avec obj {int(g.obj_idx.iloc[i])}", "doublon supprimé")
                drop_idx.add(idxs[j])
            else:
                log("boite", "doublon_classes_contradictoires", img_id, int(g.obj_idx.iloc[j]),
                    f"IoU={iou[i, j]:.2f} {cls[i]} vs {cls[j]}", "les deux boîtes supprimées")
                drop_idx.update([idxs[i], idxs[j]])
    clean = clean.drop(index=list(drop_idx)).reset_index(drop=True)

    # --- Sauvegardes ---
    clean.to_csv(clean_dir / "boxes_clean.csv", index=False)
    valid_images = ok_imgs.reset_index()[["image_id", "image_file", "real_w", "real_h"]]
    valid_images.to_csv(clean_dir / "images_clean.csv", index=False)

    an = pd.DataFrame(anomalies, columns=["niveau", "type", "image_id", "obj_idx", "detail", "action"])
    an.to_csv(res_dir / "anomalies_report.csv", index=False)
    summary = (an.groupby(["niveau", "type", "action"]).size()
               .reset_index(name="nombre").sort_values("nombre", ascending=False))
    summary.to_csv(res_dir / "anomalies_summary.csv", index=False)

    print(f"[clean] {len(boxes)} boîtes brutes -> {len(clean)} boîtes propres ; "
          f"{len(valid_images)} images valides ; {len(bad_imgs)} images retirées")
    print(summary.to_string(index=False) if len(summary) else "[clean] aucune anomalie")


# ---------------------------------------------------------------------------
# 3. EDA
# ---------------------------------------------------------------------------
def step_eda(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clean_dir = p(cfg["paths"]["clean_dir"])
    out = p(cfg["paths"]["results_dir"]) / "data"
    img_dir = p(cfg["paths"]["images_dir"])
    boxes = rcsv(clean_dir / "boxes_clean.csv")
    imgs = rcsv(clean_dir / "images_clean.csv")

    boxes["w"] = boxes.x2 - boxes.x1
    boxes["h"] = boxes.y2 - boxes.y1
    boxes["side"] = np.sqrt(boxes.w * boxes.h)
    boxes["rel_side"] = boxes.side / np.sqrt(boxes.img_w * boxes.img_h)

    per_img = boxes.groupby("image_id").agg(
        n=("cls", "size"),
        n_helmet=("cls", lambda s: (s == "helmet").sum()),
        n_no_helmet=("cls", lambda s: (s == "no_helmet").sum()))
    per_img = per_img.reindex(imgs.image_id, fill_value=0)

    # Origine probable des images : préfixe non numérique du nom de fichier
    def prefix(s):
        s = str(s)
        pre = "".join(ch for ch in s.split("_")[0] if not ch.isdigit())
        return pre if pre else "numerique"
    imgs["prefixe"] = imgs.image_id.map(prefix)
    per_img["prefixe"] = imgs.set_index("image_id").prefixe

    size_bins = [0, 16, 32, 64, 1e9]
    size_labels = ["<16 px", "16-32 px", "32-64 px", ">=64 px"]
    boxes["taille"] = pd.cut(boxes.side, size_bins, labels=size_labels, right=False)

    stats = {
        "n_images": int(len(imgs)),
        "n_images_sans_annotation": int((per_img.n == 0).sum()),
        "n_boites": int(len(boxes)),
        "par_classe": boxes.cls.value_counts().to_dict(),
        "ratio_no_helmet_sur_helmet": round(float((boxes.cls == "no_helmet").sum()
                                                  / max(1, (boxes.cls == "helmet").sum())), 2),
        "images_avec_au_moins_un_casque": int((per_img.n_helmet > 0).sum()),
        "images_avec_au_moins_un_sans_casque": int((per_img.n_no_helmet > 0).sum()),
        "tetes_par_image": per_img.n.describe().round(2).to_dict(),
        "taille_tete_px_par_classe": boxes.groupby("cls").side.describe().round(1).to_dict("index"),
        "repartition_tailles": pd.crosstab(boxes.taille, boxes.cls).to_dict(),
        "images_par_prefixe": imgs.prefixe.value_counts().to_dict(),
        "classes_par_prefixe": pd.crosstab(
            boxes.image_id.map(imgs.set_index("image_id").prefixe), boxes.cls).to_dict("index"),
        "taille_images": (imgs.real_w.astype(int).astype(str) + "x" + imgs.real_h.astype(int).astype(str))
                             .value_counts().head(10).to_dict(),
    }
    with open(out / "eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False, default=str)

    # Figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    vc = boxes.cls.value_counts().reindex(CLASSES)
    ax[0].bar(vc.index, vc.values, color=["#2a9d8f", "#e76f51"])
    for i, v in enumerate(vc.values):
        ax[0].text(i, v, f"{v}", ha="center", va="bottom")
    ax[0].set_title("Nombre de têtes par classe")
    for c, col in zip(CLASSES, ["#2a9d8f", "#e76f51"]):
        ax[1].hist(boxes.loc[boxes.cls == c, "side"].clip(upper=200), bins=50, alpha=0.6, label=c, color=col)
    ax[1].set_title("Taille des têtes (sqrt(w*h), px, tronquée à 200)")
    ax[1].legend()
    ax[2].hist(per_img.n.clip(upper=60), bins=60, color="#264653")
    ax[2].set_title("Nombre de têtes par image (tronqué à 60)")
    plt.tight_layout()
    plt.savefig(out / "eda_distributions.png", dpi=120)
    plt.close()

    ct = pd.crosstab(boxes.taille, boxes.cls)
    ct.plot(kind="bar", figsize=(7, 4), color=["#2a9d8f", "#e76f51"], rot=0,
            title="Taille des têtes par classe")
    plt.tight_layout()
    plt.savefig(out / "eda_tailles_par_classe.png", dpi=120)
    plt.close()

    # Grilles d'exemples : images contenant seulement des casques / seulement des sans-casque
    rng = np.random.default_rng(cfg["seed"])
    for name, mask in [("exemples_avec_casque", per_img.n_helmet > 0),
                       ("exemples_sans_casque_uniquement", (per_img.n_no_helmet > 0) & (per_img.n_helmet == 0))]:
        ids = per_img.index[mask].to_numpy()
        if len(ids) == 0:
            continue
        ids = rng.choice(ids, size=min(12, len(ids)), replace=False)
        fig, axes = plt.subplots(3, 4, figsize=(16, 10))
        files = imgs.set_index("image_id").image_file
        for a, img_id in zip(axes.flat, ids):
            im = Image.open(img_dir / files[img_id]).convert("RGB")
            a.imshow(im)
            for r in boxes[boxes.image_id == img_id].itertuples():
                col = "lime" if r.cls == "helmet" else "red"
                a.add_patch(plt.Rectangle((r.x1, r.y1), r.w, r.h, fill=False, color=col, lw=1))
            a.set_title(str(img_id), fontsize=8)
        for a in axes.flat:
            a.axis("off")
        plt.suptitle(f"{name} (vert = casque, rouge = sans casque)")
        plt.tight_layout()
        plt.savefig(out / f"eda_{name}.png", dpi=100)
        plt.close()

    print(f"[eda] figures et statistiques -> {out}")
    print(json.dumps({k: stats[k] for k in ("n_images", "n_boites", "par_classe",
                                             "ratio_no_helmet_sur_helmet", "images_par_prefixe")},
                     indent=2, ensure_ascii=False, default=str))


# ---------------------------------------------------------------------------
# 4. SPLIT (groupé + stratifié, gelé)
# ---------------------------------------------------------------------------
def _popcount_table():
    return np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def near_duplicate_groups(img_paths, max_dist, chunk=256):
    """Regroupe les images dont les hash perceptuels sont à distance <= max_dist (union-find)."""
    import imagehash

    hashes = np.zeros(len(img_paths), dtype=np.uint64)
    for i, f in enumerate(tqdm(img_paths, desc="phash")):
        with Image.open(f) as im:
            h = imagehash.phash(im)
        hashes[i] = np.uint64(int(str(h), 16))

    parent = np.arange(len(img_paths))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    table = _popcount_table()
    n_pairs = 0
    for s in tqdm(range(0, len(hashes), chunk), desc="quasi-doublons"):
        block = hashes[s:s + chunk]
        x = np.bitwise_xor(block[:, None], hashes[None, :])
        dist = table[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1)
        ii, jj = np.where(dist <= max_dist)
        for i, j in zip(ii + s, jj):
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
                    n_pairs += 1
    groups = np.array([find(i) for i in range(len(img_paths))])
    return groups, hashes, n_pairs


def step_split(cfg, force=False):
    splits_dir = p(cfg["paths"]["splits_dir"])
    if (splits_dir / "test.txt").exists() and not force:
        print("[split] splits/ existe déjà : le découpage est GELÉ, rien n'est modifié "
              "(utiliser --force-split seulement si l'équipe est d'accord).")
        return
    splits_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = p(cfg["paths"]["clean_dir"])
    img_dir = p(cfg["paths"]["images_dir"])
    imgs = rcsv(clean_dir / "images_clean.csv")
    boxes = rcsv(clean_dir / "boxes_clean.csv")

    groups, _, n_pairs = near_duplicate_groups(
        [img_dir / f for f in imgs.image_file], cfg["split"]["near_duplicate_hash_distance"])
    imgs["group"] = groups
    print(f"[split] {n_pairs} fusions de quasi-doublons -> {imgs.group.nunique()} groupes "
          f"pour {len(imgs)} images")
    dup_groups = imgs.groupby("group").filter(lambda g: len(g) > 1)
    dup_groups.sort_values("group").to_csv(p(cfg["paths"]["results_dir"]) / "data" / "near_duplicates.csv",
                                           index=False)

    # Strate de chaque groupe : contient au moins un casque ? (classe rare)
    has_helmet = boxes[boxes.cls == "helmet"].image_id.unique()
    imgs["has_helmet"] = imgs.image_id.isin(has_helmet)
    g = imgs.groupby("group").agg(n=("image_id", "size"), has_helmet=("has_helmet", "any"))

    rng = np.random.default_rng(cfg["seed"])
    fr = cfg["split"]
    assign = {}
    for _, stratum in g.groupby("has_helmet"):
        order = rng.permutation(stratum.index.to_numpy())
        total = stratum.n.sum()
        cum = 0
        for gid in order:
            frac = cum / total
            assign[gid] = "train" if frac < fr["train"] else ("val" if frac < fr["train"] + fr["val"] else "test")
            cum += stratum.n[gid]
    imgs["split"] = imgs.group.map(assign)

    for s in SPLITS:
        ids = sorted(imgs.loc[imgs.split == s, "image_id"].astype(str))
        (splits_dir / f"{s}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    # Statistiques de contrôle
    b = boxes.merge(imgs[["image_id", "split"]], on="image_id")
    st = pd.DataFrame({
        "images": imgs.split.value_counts(),
        "images_avec_casque": imgs[imgs.has_helmet].split.value_counts(),
        "helmet": b[b.cls == "helmet"].split.value_counts(),
        "no_helmet": b[b.cls == "no_helmet"].split.value_counts(),
    }).reindex(SPLITS).fillna(0).astype(int)
    st["%images"] = (100 * st.images / st.images.sum()).round(1)
    st["%helmet_parmi_tetes"] = (100 * st.helmet / (st.helmet + st.no_helmet).clip(lower=1)).round(1)
    st.to_csv(splits_dir / "split_stats.csv")
    # Vérification : aucun groupe partagé entre deux ensembles
    assert imgs.groupby("group").split.nunique().max() == 1, "fuite : un groupe est dans 2 ensembles"
    print("[split] découpage créé et gelé dans splits/ :")
    print(st.to_string())


def load_split(cfg):
    splits_dir = p(cfg["paths"]["splits_dir"])
    out = {}
    for s in SPLITS:
        for line in (splits_dir / f"{s}.txt").read_text(encoding="utf-8").split():
            out[line] = s
    return out


# ---------------------------------------------------------------------------
# 5. EXPORT (YOLO + torchvision)
# ---------------------------------------------------------------------------
def step_export(cfg):
    clean_dir = p(cfg["paths"]["clean_dir"])
    img_dir = p(cfg["paths"]["images_dir"])
    yolo_dir = p(cfg["paths"]["yolo_dir"])
    tv_dir = p(cfg["paths"]["clean_dir"]).parent / "torchvision"
    imgs = rcsv(clean_dir / "images_clean.csv")
    boxes = rcsv(clean_dir / "boxes_clean.csv")
    split_of = load_split(cfg)
    imgs["split"] = imgs.image_id.map(split_of)
    by_img = dict(tuple(boxes.groupby("image_id")))

    for s in SPLITS:
        (yolo_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
    tv_dir.mkdir(parents=True, exist_ok=True)
    tv = {s: [] for s in SPLITS}

    for r in tqdm(imgs.itertuples(), total=len(imgs), desc="export"):
        if pd.isna(r.split):
            continue
        src = img_dir / r.image_file
        dst = yolo_dir / "images" / r.split / r.image_file
        if not dst.exists():
            shutil.copy2(src, dst)
        W, H = r.real_w, r.real_h
        g = by_img.get(r.image_id)
        lines, tv_boxes, tv_labels = [], [], []
        if g is not None:
            for b in g.itertuples():
                xc, yc = (b.x1 + b.x2) / 2 / W, (b.y1 + b.y2) / 2 / H
                w, h = (b.x2 - b.x1) / W, (b.y2 - b.y1) / H
                lines.append(f"{YOLO_IDS[b.cls]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                tv_boxes.append([round(b.x1, 2), round(b.y1, 2), round(b.x2, 2), round(b.y2, 2)])
                tv_labels.append(FRCNN_IDS[b.cls])
        # fichier vide = image négative (accepté par Ultralytics)
        (yolo_dir / "labels" / r.split / f"{Path(r.image_file).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        tv[r.split].append({"image_id": r.image_id, "file": r.image_file, "width": int(W), "height": int(H),
                            "boxes": tv_boxes, "labels": tv_labels})

    yaml_txt = (f"path: {yolo_dir.as_posix()}\n"
                "train: images/train\nval: images/val\ntest: images/test\n"
                "names:\n" + "".join(f"  {YOLO_IDS[c]}: {c}\n" for c in CLASSES))
    (yolo_dir / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    for s in SPLITS:
        with open(tv_dir / f"{s}.json", "w", encoding="utf-8") as f:
            json.dump({"images_dir": img_dir.as_posix(),
                       "label_map": {str(v): k for k, v in FRCNN_IDS.items()} | {"0": "background"},
                       "box_format": "xyxy_pixels", "images": tv[s]}, f)
    print(f"[export] YOLO -> {yolo_dir} (data.yaml) ; torchvision -> {tv_dir}")


# ---------------------------------------------------------------------------
# 6. CROPS (vignettes de classification)
# ---------------------------------------------------------------------------
def step_crops(cfg):
    clean_dir = p(cfg["paths"]["clean_dir"])
    img_dir = p(cfg["paths"]["images_dir"])
    crops_dir = p(cfg["paths"]["crops_dir"])
    cc = cfg["crops"]
    size, margin, min_head = cc["size"], cc["margin"], cc["min_head_size"]

    imgs = rcsv(clean_dir / "images_clean.csv").set_index("image_id")
    boxes = rcsv(clean_dir / "boxes_clean.csv")
    split_of = load_split(cfg)
    boxes["split"] = boxes.image_id.map(split_of)
    for s in SPLITS:
        for c in CLASSES:
            (crops_dir / s / c).mkdir(parents=True, exist_ok=True)

    rows, skipped = [], 0
    for img_id, g in tqdm(boxes.groupby("image_id"), desc="crops"):
        with Image.open(img_dir / imgs.at[img_id, "image_file"]) as im:
            im = im.convert("RGB")
            W, H = im.size
            for b in g.itertuples():
                w, h = b.x2 - b.x1, b.y2 - b.y1
                if min(w, h) < min_head or pd.isna(b.split):
                    skipped += 1
                    continue
                # boîte carrée centrée + marge, limitée à l'image
                side = max(w, h) * (1 + 2 * margin)
                cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
                box = (max(0, cx - side / 2), max(0, cy - side / 2),
                       min(W, cx + side / 2), min(H, cy + side / 2))
                crop = im.crop(tuple(int(round(v)) for v in box)).resize((size, size), Image.BILINEAR)
                fname = f"{img_id}_{b.obj_idx}.png"
                crop.save(crops_dir / b.split / b.cls / fname)
                rows.append({"file": f"{b.split}/{b.cls}/{fname}", "split": b.split, "cls": b.cls,
                             "label": YOLO_IDS[b.cls], "image_id": img_id, "obj_idx": b.obj_idx,
                             "head_w": round(w, 1), "head_h": round(h, 1)})

    idx = pd.DataFrame(rows)
    idx.to_csv(crops_dir / "crops_index.csv", index=False)
    print(f"[crops] {len(idx)} vignettes {size}x{size} ({skipped} têtes ignorées car < {min_head} px)")
    print(pd.crosstab(idx.split, idx.cls).reindex(SPLITS).to_string())


# ---------------------------------------------------------------------------
STEPS = ["parse", "clean", "eda", "split", "export", "crops"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--force-split", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    for s in STEPS:
        if s not in args.steps:
            continue
        print(f"\n===== {s.upper()} =====")
        if s == "split":
            step_split(cfg, force=args.force_split)
        else:
            globals()[f"step_{s}"](cfg)


if __name__ == "__main__":
    main()

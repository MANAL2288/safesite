"""Évaluation commune des deux détecteurs (EF3) et robustesse (ENF4).

    python -m src.detect.evaluate --detector yolo  --split val
    python -m src.detect.evaluate --detector frcnn --split val

Lit les détections brutes de predict.py, applique la NMS, puis calcule :
mAP@0.5, mAP@0.5:0.95, rappel/précision par classe, alerte par image et sous-ensembles.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.ops import box_iou

from src.common import CLASSES, ROOT
from src.detect.common import (check_split, compute_map, gt_tensors, images_dir,
                               load_gt, nms_per_class, pred_tensors, write_json)

SIZES = [("<16 px", 0, 16), ("16-32 px", 16, 32), ("32-64 px", 32, 64), (">=64 px", 64, 1e9)]


def match(pred, gt, iou_thr=0.5):
    """Appariement glouton par score décroissant, classe par classe.
    Renvoie (tp par prédiction, trouvé par boîte réelle)."""
    tp = np.zeros(len(pred["labels"]), bool)
    found = np.zeros(len(gt["labels"]), bool)
    if len(tp) and len(found):
        iou = box_iou(pred["boxes"], gt["boxes"])
        iou[pred["labels"][:, None] != gt["labels"][None, :]] = 0
        for i in torch.argsort(pred["scores"], descending=True).tolist():
            row = iou[i].numpy().copy()
            row[found] = 0
            j = int(row.argmax())
            if row[j] >= iou_thr:
                tp[i] = found[j] = True
    return tp, found


def operating_point(preds, gts, conf):
    """Rappel et précision par classe au seuil de confiance `conf` (IoU 0,5)."""
    n = defaultdict(int)
    by_size = defaultdict(lambda: [0, 0])
    for p, g in zip(preds, gts):
        keep = p["scores"] >= conf
        p = {k: v[keep] for k, v in p.items()}
        tp, found = match(p, g)
        for c, name in enumerate(CLASSES):
            is_p, is_g = (p["labels"] == c).numpy(), (g["labels"] == c).numpy()
            n[name, "tp"] += int(tp[is_p].sum())
            n[name, "pred"] += int(is_p.sum())
            n[name, "gt"] += int(is_g.sum())
        side = ((g["boxes"][:, 2] - g["boxes"][:, 0]) * (g["boxes"][:, 3] - g["boxes"][:, 1])).sqrt()
        for s, c, ok in zip(side.tolist(), g["labels"].tolist(), found):
            label = next(l for l, lo, hi in SIZES if lo <= s < hi)
            by_size[label, CLASSES[c]][0] += int(ok)
            by_size[label, CLASSES[c]][1] += 1
        # alerte image : au moins une tête sans casque
        real, said = bool((g["labels"] == 1).any()), bool((p["labels"] == 1).any())
        n["alert", "tp"] += real and said
        n["alert", "pred"] += said
        n["alert", "gt"] += real
    out = {}
    for name in CLASSES + ["alert"]:
        out[f"recall_{name}"] = round(n[name, "tp"] / n[name, "gt"], 4) if n[name, "gt"] else None
        out[f"precision_{name}"] = round(n[name, "tp"] / n[name, "pred"], 4) if n[name, "pred"] else None
    sizes = [{"taille": l, "classe": c, "tetes": by_size[l, c][1],
              "rappel": round(by_size[l, c][0] / by_size[l, c][1], 4)}
             for l, _, _ in SIZES for c in CLASSES if by_size[l, c][1]]
    return out, sizes


def subsets(records):
    """Sous-ensembles d'images pour ENF4 : source, densité, luminosité."""
    lum = []
    for r in records:
        im = Image.open(images_dir() / r["file"])
        im.draft("L", (64, 64))
        lum.append(np.asarray(im.convert("L").resize((64, 64)), np.float32).mean())
    lo, hi = np.quantile(lum, [1 / 3, 2 / 3])
    groups = defaultdict(list)
    for i, (r, l) in enumerate(zip(records, lum)):
        classroom = str(r["image_id"]).startswith(("PartA", "PartB"))
        groups["source", "salle de classe" if classroom else "chantier"].append(i)
        n = len(r["labels"])
        groups["densite", "0-5 têtes" if n <= 5 else "6-20 têtes" if n <= 20 else ">20 têtes"].append(i)
        groups["luminosite", "sombre" if l <= lo else "moyenne" if l <= hi else "claire"].append(i)
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=["yolo", "frcnn"], required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--detections")
    ap.add_argument("--conf", type=float, default=0.25, help="seuil du point de fonctionnement")
    ap.add_argument("--nms-iou", type=float, default=0.5)
    args = ap.parse_args()
    check_split(args.split, args.final)

    path = args.detections or ROOT / "results" / "detections" / f"{args.detector}_{args.split}.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    records = load_gt(args.split)
    missing = [r["file"] for r in records if r["file"] not in raw]
    if missing:
        raise SystemExit(f"{len(missing)} images sans détections dans {path} : relancer predict.py sur tout le split.")

    preds = [pred_tensors(nms_per_class(raw[r["file"]], args.nms_iou)) for r in records]
    gts = [gt_tensors(r) for r in records]
    out = ROOT / "results" / "detect" / args.detector
    out.mkdir(parents=True, exist_ok=True)

    op, sizes = operating_point(preds, gts, args.conf)
    summary = {"detector": args.detector, "split": args.split, "n_images": len(records),
               "conf": args.conf, "nms_iou": args.nms_iou, **compute_map(preds, gts), **op}
    write_json(summary, out / f"metrics_{args.split}.json")
    print(json.dumps(summary, indent=2))

    pd.DataFrame(sizes).to_csv(out / f"robustesse_taille_{args.split}.csv", index=False)
    rows = []
    for (kind, name), idx in sorted(subsets(records).items()):
        p, g = [preds[i] for i in idx], [gts[i] for i in idx]
        rows.append({"critere": kind, "sous_ensemble": name, "images": len(idx),
                     "tetes_sans_casque": int(sum((x["labels"] == 1).sum() for x in g)),
                     **compute_map(p, g), **operating_point(p, g, args.conf)[0]})
    pd.DataFrame(rows).to_csv(out / f"robustesse_{args.split}.csv", index=False)
    sweep = [{"conf": c, **operating_point(preds, gts, c)[0]} for c in (0.05, 0.1, 0.15, 0.25, 0.35, 0.5)]
    pd.DataFrame(sweep).to_csv(out / f"seuils_{args.split}.csv", index=False)

    print(pd.DataFrame(sizes).to_string(index=False))
    print(pd.DataFrame(rows)[["critere", "sous_ensemble", "images", "map50", "recall_no_helmet"]].to_string(index=False))
    print(pd.DataFrame(sweep)[["conf", "recall_no_helmet", "precision_no_helmet", "recall_alert"]].to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

"""YOLO11 (détecteur à un étage), EF3. YOLO11 garde une NMS, ce qui permet à C d'appliquer la sienne.

    python -m src.detect.train_yolo --run Y1_ref --max-train 2000 --epochs 5
    python -m src.detect.train_yolo --run Y2_img960 --imgsz 960 --batch 8 --max-train 2000 --epochs 5
    python -m src.detect.train_yolo --run FINAL --epochs 50

Relancer la même commande après une coupure reprend au dernier epoch (--out sur Drive).
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
import yaml

from src.common import CLASSES, ROOT, load_config, set_seed
from src.detect.common import load_gt, subsample


def data_yaml(args, seed, out):
    """data.yaml ; avec --max-train, même sous-échantillon que Faster R-CNN."""
    yolo = ROOT / load_config()["paths"]["yolo_dir"]
    lists = {}
    for split, n in (("train", args.max_train), ("val", args.max_val)):
        recs = subsample(load_gt(split), n, seed)
        lst = out / f"{split}.txt"
        lst.write_text("\n".join((yolo / "images" / split / r["file"]).as_posix() for r in recs))
        lists[split] = lst.as_posix()
    path = out / "data.yaml"
    path.write_text(yaml.safe_dump({**lists, "names": dict(enumerate(CLASSES))}))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "runs" / "yolo"), help="dossier des runs (Drive sur Colab)")
    args = ap.parse_args()

    from ultralytics import YOLO

    seed = load_config()["seed"]
    set_seed(seed)
    out = Path(args.out).resolve()
    wdir = out / args.run
    wdir.mkdir(parents=True, exist_ok=True)
    data = data_yaml(args, seed, wdir)
    device = 0 if torch.cuda.is_available() else "cpu"
    last = wdir / "weights" / "last.pt"

    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("epoch", -1) >= 0:  # -1 = entraînement terminé
            YOLO(last).train(resume=True)
        else:
            print("Run déjà terminé : copie des résultats seulement.")
    else:
        YOLO(args.model).train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                               seed=seed, deterministic=True, project=str(out), name=args.run,
                               exist_ok=True, device=device, workers=args.workers, patience=15)

    rdir = ROOT / "results" / "detect" / "yolo" / args.run
    rdir.mkdir(parents=True, exist_ok=True)
    for f in ("results.csv", "results.png", "args.yaml", "confusion_matrix.png", "BoxPR_curve.png"):
        if (wdir / f).exists():
            shutil.copy2(wdir / f, rdir / f)
    (rdir / "config.json").write_text(json.dumps(
        {**vars(args), "seed": seed,
         "device": torch.cuda.get_device_name() if device == 0 else "cpu"}, indent=2))
    print(f"Meilleurs poids : {wdir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()

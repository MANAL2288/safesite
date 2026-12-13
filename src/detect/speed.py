"""ENF2 (vitesse) et ENF3 (légèreté) : mêmes conditions pour les deux détecteurs.

    python -m src.detect.speed --detector yolo  --weights .../best.pt --imgsz 640
    python -m src.detect.speed --detector frcnn --weights .../best.pt

Batch de 1, 20 images de chauffe, images déjà décodées en mémoire ;
le temps inclut prétraitement, réseau et NMS.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.common import ROOT
from src.detect.common import MAX_DET, images_dir, load_gt, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=["yolo", "frcnn"], required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO seulement")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = load_gt("val")[: args.n + args.warmup]
    warmup = min(args.warmup, len(records) - 1)
    images = [Image.open(images_dir() / r["file"]).convert("RGB") for r in records]

    if args.detector == "yolo":
        from ultralytics import YOLO
        model = YOLO(args.weights)
        n_params = sum(p.numel() for p in model.model.parameters())

        def run(im):
            model.predict(im, imgsz=args.imgsz, conf=args.conf, iou=args.nms_iou, max_det=MAX_DET,
                          device=device, verbose=False)[0].boxes.data.cpu()
        imgsz = args.imgsz
    else:
        from src.detect.train_frcnn import load_frcnn
        model = load_frcnn(args.weights, device)
        model.roi_heads.score_thresh, model.roi_heads.nms_thresh = args.conf, args.nms_iou
        n_params = sum(p.numel() for p in model.parameters())
        imgsz = model.transform.max_size

        def run(im):
            with torch.no_grad():
                model([TF.to_tensor(im).to(device)])[0]["boxes"].cpu()

    times = []
    for i, im in enumerate(images):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run(im)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)

    res = {"detector": args.detector, "imgsz": imgsz, "n_images": len(times), "warmup": warmup,
           "ms_moyen": round(float(np.mean(times)), 2), "ms_ecart_type": round(float(np.std(times)), 2),
           "ms_p95": round(float(np.percentile(times, 95)), 2), "fps": round(1000 / float(np.mean(times)), 1),
           "parametres": int(n_params), "poids_Mo": round(Path(args.weights).stat().st_size / 1e6, 1),
           "materiel": torch.cuda.get_device_name() if device == "cuda" else platform.processor() or "cpu",
           "torch": torch.__version__}
    write_json(res, ROOT / "results" / "detect" / args.detector / "vitesse.json")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

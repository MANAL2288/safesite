"""Détections BRUTES (avant NMS) au format d'équipe, pour l'évaluation et pour C.

    python -m src.detect.predict --detector yolo  --weights .../best.pt --split val --imgsz 640
    python -m src.detect.predict --detector frcnn --weights .../best.pt --split val

Sortie : results/detections/<detecteur>_<split>.json
         {"<nom_fichier_image>": [{"box": [x1,y1,x2,y2], "cls": "...", "score": s}, ...]}
"""
import argparse

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

from src.common import ROOT, load_config, set_seed
from src.detect.common import (RAW_CONF, RAW_MAX_DET, check_split, images_dir,
                               load_gt, to_dets, write_json)


def raw_predictor(detector, weights, imgsz, device):
    """Renvoie une fonction chemin_image -> détections sans suppression des non-maxima."""
    if detector == "yolo":
        from ultralytics import YOLO
        model = YOLO(weights)

        def run(path):
            # iou=1.0 : aucune boîte n'est supprimée par la NMS
            b = model.predict(str(path), imgsz=imgsz, conf=RAW_CONF, iou=1.0, max_det=RAW_MAX_DET,
                              device=device, verbose=False)[0].boxes
            return to_dets(b.xyxy.cpu(), b.conf.cpu(), b.cls.cpu().long())
        return run

    from src.detect.train_frcnn import load_frcnn
    model = load_frcnn(weights, device)  # la taille d'entrée est enregistrée dans les poids
    model.roi_heads.nms_thresh = 1.0
    model.roi_heads.score_thresh = RAW_CONF
    model.roi_heads.detections_per_img = RAW_MAX_DET

    @torch.no_grad()
    def run(path):
        img = TF.to_tensor(Image.open(path).convert("RGB")).to(device)
        o = model([img])[0]
        return to_dets(o["boxes"].cpu(), o["scores"].cpu(), o["labels"].cpu() - 1)
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=["yolo", "frcnn"], required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="autorise le test (semaine 5)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO seulement")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    check_split(args.split, args.final)
    set_seed(load_config()["seed"])

    run = raw_predictor(args.detector, args.weights, args.imgsz, "cuda" if torch.cuda.is_available() else "cpu")
    records = load_gt(args.split)
    if args.max_images:
        records = records[:args.max_images]
    out = args.out or ROOT / "results" / "detections" / f"{args.detector}_{args.split}.json"
    write_json({r["file"]: run(images_dir() / r["file"]) for r in tqdm(records, desc=args.detector)}, out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

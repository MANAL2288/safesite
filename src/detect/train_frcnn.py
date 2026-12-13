"""Faster R-CNN ResNet-50 FPN (détecteur à deux étages), EF3.

    python -m src.detect.train_frcnn --run F1_ref --max-train 2000 --epochs 5
    python -m src.detect.train_frcnn --run F2_small_anchors --anchors small --max-train 2000 --epochs 5
    python -m src.detect.train_frcnn --run FINAL --anchors small --epochs 12

Relancer la même commande après une coupure Colab reprend au dernier epoch (--out sur Drive).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_Weights,
                                          fasterrcnn_resnet50_fpn)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

from src.common import ROOT, load_config, set_seed
from src.detect.common import (MAX_DET, compute_map, gt_tensors, images_dir,
                               load_gt, subsample)

ANCHORS = {"default": (32, 64, 128, 256, 512), "small": (8, 16, 32, 64, 128)}


class HeadDataset(Dataset):
    def __init__(self, records, train=False):
        self.records, self.train, self.dir = records, train, images_dir()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = TF.to_tensor(Image.open(self.dir / r["file"]).convert("RGB"))
        boxes = torch.tensor(r["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(r["labels"], dtype=torch.int64)  # 1 = helmet, 2 = no_helmet
        if self.train:
            if torch.rand(1) < 0.5:  # retournement horizontal
                img = img.flip(-1)
                W = img.shape[-1]
                boxes = torch.stack([W - boxes[:, 2], boxes[:, 1], W - boxes[:, 0], boxes[:, 3]], 1)
            img = TF.adjust_brightness(img, 1 + 0.3 * (torch.rand(1).item() - 0.5))
        return img, {"boxes": boxes, "labels": labels}


def collate(batch):
    return tuple(zip(*batch))


def build_model(anchors="default", imgsz=640, pretrained=True):
    """Construit le modèle ; imgsz = côté le plus long, comme pour YOLO."""
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
        weights_backbone=None, min_size=imgsz, max_size=imgsz, box_detections_per_img=MAX_DET)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, 3)  # fond + 2 classes
    sizes = tuple((s,) for s in ANCHORS[anchors])
    model.rpn.anchor_generator = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))
    return model


def load_frcnn(weights, device):
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    model = build_model(ck["anchors"], ck["imgsz"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    preds, targets = [], []
    for imgs, tgts in loader:
        outs = model([i.to(device) for i in imgs])
        for o, t in zip(outs, tgts):
            preds.append({"boxes": o["boxes"].cpu(), "scores": o["scores"].cpu(), "labels": o["labels"].cpu() - 1})
            targets.append({"boxes": t["boxes"], "labels": t["labels"] - 1})
    return compute_map(preds, targets)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--anchors", choices=list(ANCHORS), default="default")
    ap.add_argument("--max-train", type=int, default=0, help="0 = tout le train")
    ap.add_argument("--max-val", type=int, default=0, help="0 = toute la validation")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "runs" / "frcnn"), help="dossier des poids (Drive sur Colab)")
    ap.add_argument("--no-pretrained", action="store_true", help="pour les tests rapides seulement")
    args = ap.parse_args()

    seed = load_config()["seed"]
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = subsample(load_gt("train"), args.max_train, seed)
    val = subsample(load_gt("val"), args.max_val, seed)
    dl_train = DataLoader(HeadDataset(train, True), args.batch, shuffle=True,
                          num_workers=args.workers, collate_fn=collate)
    dl_val = DataLoader(HeadDataset(val), args.batch, num_workers=args.workers, collate_fn=collate)

    model = build_model(args.anchors, args.imgsz, not args.no_pretrained).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    total = args.epochs * len(dl_train)
    warm = min(500, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    wdir = Path(args.out) / args.run
    wdir.mkdir(parents=True, exist_ok=True)
    rdir = ROOT / "results" / "detect" / "frcnn" / args.run
    rdir.mkdir(parents=True, exist_ok=True)
    start, best, history = 0, -1.0, []
    if (wdir / "last.pt").exists():
        ck = torch.load(wdir / "last.pt", map_location="cpu", weights_only=True)
        if ck["args"] != vars(args):
            raise SystemExit(f"{wdir} contient un run avec d'autres options : changer --run.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        print(f"Reprise après l'epoch {start}")

    for epoch in range(start, args.epochs):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for it, (imgs, tgts) in enumerate(dl_train, 1):
            imgs = [i.to(device) for i in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            with torch.autocast(device, enabled=device == "cuda"):
                loss = sum(model(imgs, tgts).values())
            if not torch.isfinite(loss):
                raise SystemExit("Perte non finie : réduire --lr.")
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old:
                sched.step()
            loss_sum += loss.item()
            if it % 100 == 0:
                print(f"  epoch {epoch + 1} [{it}/{len(dl_train)}] perte {loss_sum / it:.3f}", flush=True)

        m = validate(model, dl_val, device)
        row = {"epoch": epoch + 1, "train_loss": round(loss_sum / len(dl_train), 4), **m,
               "minutes": round((time.time() - t0) / 60, 1)}
        history.append(row)
        print(row, flush=True)
        slim = {"model": model.state_dict(), "anchors": args.anchors, "imgsz": args.imgsz}
        if m["map50_95"] > best:  # même critère de sélection que YOLO (proche de sa « fitness »)
            best = m["map50_95"]
            torch.save(slim, wdir / "best.pt")
        torch.save({**slim, "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch + 1,
                    "best": best, "history": history, "args": vars(args)}, wdir / "last.pt")
        keys = list(dict.fromkeys(k for r in history for k in r))
        with open(rdir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(history)

    (rdir / "config.json").write_text(json.dumps(
        {**vars(args), "seed": seed, "n_train": len(train), "n_val": len(val), "best_map50_95": best,
         "device": torch.cuda.get_device_name() if device == "cuda" else "cpu"}, indent=2))
    print(f"Meilleurs poids : {wdir / 'best.pt'}")


if __name__ == "__main__":
    main()

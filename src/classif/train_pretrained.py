"""Classification des têtes avec un modèle PRÉ-ENTRAÎNÉ (ResNet-18) — Personne A (EF2).

Deux modes :
  --mode extract  : extraction de caractéristiques. Tout le réseau est gelé,
                    seule la dernière couche (fc) est entraînée.
  --mode finetune : fine-tuning. Tout le réseau est ré-entraîné.

Plan d'expériences (un facteur à la fois) : on change UN seul argument par run
(--optimizer, --lr, --weight-decay, --dropout) et on compare dans
results/classif/resnet18/experiments.csv.

Le meilleur epoch est choisi sur VAL (F1 macro). Le test n'est jamais utilisé ici.

Vitesse : toutes les vignettes 64x64 sont chargées une fois en mémoire, puis
le redimensionnement, l'augmentation et la normalisation sont faits sur le GPU.

Exemples (depuis la racine du dépôt) :
  python -m src.classif.train_pretrained --mode extract  --run extract_adam_lr1e-3
  python -m src.classif.train_pretrained --mode finetune --run ft_adam_lr1e-4 --lr 1e-4
  python -m src.classif.train_pretrained --mode finetune --run ft_sgd_lr1e-3 --optimizer sgd --lr 1e-3
  # expériences rapides sur un sous-échantillon de train :
  python -m src.classif.train_pretrained --mode finetune --run test_rapide --max-train 20000 --epochs 3
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from src.classif.eval import compute_metrics, print_metrics, save_metrics
from src.common import ROOT, load_config, set_seed

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def load_split(idx, crops_dir, split, max_n=None, seed=42):
    df = idx[idx.split == split]
    if max_n and len(df) > max_n:  # sous-échantillon stratifié
        df = pd.concat([g.sample(frac=max_n / len(df), random_state=seed) for _, g in df.groupby("cls")])
    imgs = np.zeros((len(df), 64, 64, 3), dtype=np.uint8)
    for i, f in enumerate(tqdm(df.file, desc=f"chargement {split}")):
        with Image.open(crops_dir / f) as im:
            imgs[i] = np.asarray(im.convert("RGB").resize((64, 64)))
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous()  # N, 3, 64, 64 (uint8)
    y = torch.from_numpy(df.label.to_numpy().copy()).long()            # 0 = helmet, 1 = no_helmet
    return x, y


def gpu_preprocess(xb, img_size, train):
    """uint8 (N,3,64,64) -> float normalisé (N,3,img_size,img_size), sur le device de xb."""
    x = xb.float() / 255.0
    if train:
        flip = torch.rand(x.size(0), device=x.device) < 0.5          # retournement horizontal
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
        b = 1 + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5) * 0.3  # luminosité ±15 %
        x = (x * b).clamp(0, 1)
    if img_size != 64:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


# ---------------------------------------------------------------------------
# Modèle
# ---------------------------------------------------------------------------
def build_model(mode, dropout, pretrained=True):
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    in_f = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2)) if dropout > 0 else nn.Linear(in_f, 2)
    if mode == "extract":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("fc.")
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def predict(model, x, y, img_size, device, bs, criterion):
    model.eval()
    preds, losses = [], []
    for i in range(0, len(x), bs):
        xb = gpu_preprocess(x[i:i + bs].to(device, non_blocking=True), img_size, train=False)
        yb = y[i:i + bs].to(device)
        out = model(xb)
        losses.append(criterion(out, yb).item() * len(yb))
        preds.append(out.argmax(1).cpu())
    return torch.cat(preds).numpy(), sum(losses) / len(x)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["extract", "finetune"], required=True)
    ap.add_argument("--run", required=True, help="nom de l'expérience (dossier de résultats)")
    ap.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3, help="arrêt si le F1 val ne progresse plus")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--img-size", type=int, default=128, help="taille d'entrée du réseau (64, 128 ou 224)")
    ap.add_argument("--class-weights", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--max-train", type=int, default=None, help="sous-échantillon de train (expériences rapides)")
    ap.add_argument("--no-pretrained", action="store_true", help="(tests uniquement) sans poids ImageNet")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device = {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    crops_dir = ROOT / cfg["paths"]["crops_dir"]
    out_dir = ROOT / cfg["paths"]["results_dir"] / "classif" / "resnet18" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    w_dir = ROOT / cfg["paths"]["weights_dir"]
    w_dir.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(crops_dir / "crops_index.csv", dtype={"image_id": str})
    x_tr, y_tr = load_split(idx, crops_dir, "train", args.max_train, cfg["seed"])
    x_va, y_va = load_split(idx, crops_dir, "val")
    print(f"[données] train = {len(y_tr)} (helmet {int((y_tr == 0).sum())}) | val = {len(y_va)}")

    # Perte pondérée contre le déséquilibre : poids = N / (2 * N_classe)
    counts = torch.bincount(y_tr, minlength=2).float()
    weights = (counts.sum() / (2 * counts)) if args.class_weights == "balanced" else torch.ones(2)
    print(f"[perte] CrossEntropy, poids des classes [helmet, no_helmet] = {weights.numpy().round(3)}")
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    eval_criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    model = build_model(args.mode, args.dropout, pretrained=not args.no_pretrained).to(device)
    total, trainable = count_params(model)
    print(f"[modèle] ResNet-18 ({args.mode}) : {total:,} paramètres dont {trainable:,} entraînables")

    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adam":
        opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)

    history, best_f1, best_epoch, bad = [], -1, 0, 0
    g = torch.Generator().manual_seed(cfg["seed"])
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        if args.mode == "extract":
            model.eval()          # BatchNorm gelé en extraction
            model.fc.train()
        perm = torch.randperm(len(x_tr), generator=g)
        run_loss, run_ok = 0.0, 0
        for i in tqdm(range(0, len(perm), args.batch_size), desc=f"epoch {epoch}", leave=False):
            ids = perm[i:i + args.batch_size]
            xb = gpu_preprocess(x_tr[ids].to(device, non_blocking=True), args.img_size, train=True)
            yb = y_tr[ids].to(device)
            out = model(xb)
            loss = criterion(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(ids)
            run_ok += (out.argmax(1) == yb).sum().item()

        tr_loss_eval = run_loss / len(x_tr)
        va_pred, va_loss = predict(model, x_va, y_va, args.img_size, device, args.batch_size * 2, eval_criterion)
        m = compute_metrics(y_va.numpy(), va_pred)
        row = {"epoch": epoch, "train_loss": round(tr_loss_eval, 4), "train_acc": round(run_ok / len(x_tr), 4),
               "val_loss": round(va_loss, 4), "val_f1_macro": m["f1_macro"],
               "val_recall_no_helmet": m["recall_no_helmet"],
               "val_f1_helmet": m["par_classe"]["helmet"]["f1"], "time_s": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {epoch:>2} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | "
              f"val loss {row['val_loss']:.4f} F1 macro {row['val_f1_macro']:.3f} "
              f"rappel no_helmet {row['val_recall_no_helmet']:.3f} | {row['time_s']} s")

        if m["f1_macro"] > best_f1:
            best_f1, best_epoch, bad = m["f1_macro"], epoch, 0
            torch.save(model.state_dict(), w_dir / f"resnet18_{args.run}.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[arrêt anticipé] pas d'amélioration depuis {args.patience} epochs")
                break

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # Évaluation finale sur VAL avec les meilleurs poids
    model.load_state_dict(torch.load(w_dir / f"resnet18_{args.run}.pt", map_location=device))
    va_pred, _ = predict(model, x_va, y_va, args.img_size, device, args.batch_size * 2, eval_criterion)
    m = compute_metrics(y_va.numpy(), va_pred)
    print_metrics(m, f"VAL — meilleur epoch {best_epoch}")
    save_metrics(m, out_dir, "val", f"ResNet-18 {args.mode} — val")
    pd.DataFrame({"y_true": y_va.numpy(), "y_pred": va_pred}).to_csv(out_dir / "predictions_val.csv", index=False)

    # Courbes d'apprentissage
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h.epoch, h.train_loss, "o-", label="train")
    ax[0].plot(h.epoch, h.val_loss, "o-", label="val")
    ax[0].set_title("Perte (cross-entropy pondérée)")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(h.epoch, h.val_f1_macro, "o-", label="F1 macro (val)")
    ax[1].plot(h.epoch, h.val_recall_no_helmet, "o-", label="rappel no_helmet (val)")
    ax[1].plot(h.epoch, h.val_f1_helmet, "o-", label="F1 helmet (val)")
    ax[1].axvline(best_epoch, ls="--", color="gray")
    ax[1].set_title("Métriques de validation")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    plt.suptitle(f"ResNet-18 {args.mode} — {args.run}")
    plt.tight_layout()
    plt.savefig(out_dir / "courbes.png", dpi=120)
    plt.close()

    # Récapitulatif des expériences (une ligne par run)
    w_path = w_dir / f"resnet18_{args.run}.pt"
    summary = {"run": args.run, "mode": args.mode, "optimizer": args.optimizer, "lr": args.lr,
               "weight_decay": args.weight_decay, "dropout": args.dropout, "img_size": args.img_size,
               "class_weights": args.class_weights, "max_train": args.max_train or len(y_tr),
               "epochs_faits": len(history), "best_epoch": best_epoch,
               "val_f1_macro": m["f1_macro"], "val_recall_no_helmet": m["recall_no_helmet"],
               "val_precision_helmet": m["par_classe"]["helmet"]["precision"],
               "val_recall_helmet": m["par_classe"]["helmet"]["recall"],
               "params_total": total, "params_entrainables": trainable,
               "poids_Mo": round(w_path.stat().st_size / 1e6, 1), "device": device}
    exp_csv = out_dir.parent / "experiments.csv"
    exp = pd.DataFrame([summary])
    if exp_csv.exists():
        exp = pd.concat([pd.read_csv(exp_csv), exp], ignore_index=True)
    exp.to_csv(exp_csv, index=False)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"seed": cfg["seed"]}, f, indent=2)
    print(f"\n[ok] résultats -> {out_dir}\n[ok] poids -> {w_path}\n[ok] récapitulatif -> {exp_csv}")


if __name__ == "__main__":
    main()

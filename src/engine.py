"""Shared training code used by every model folder under models/.

A model folder provides a small module (model.py) with:
    NAME          short name written to the results
    KIND          "network" (trained by gradient descent) or "probe" (frozen features + logistic regression)
    LR            default learning rate
    build(n_classes, img)          -> torch module
    param_groups(model, lr)        -> optimizer parameter groups   (network only)

This file holds everything that is the same for all models: image loading,
augmentation, prediction, and the hold-out protocol.

Hold-out protocol. labels.csv carries the columns written by make_split.py:
    split == "test"   20% of patients, never used for training or model selection
    split == "train"  80% of patients, divided into 5 folds (cv_fold)
For every retrain (seed) and every fold k the model trains on the other four
folds, stops on the validation loss of fold k, then predicts fold k and the
test set. Outputs under <out>/:
    results.csv               one row per (experiment, seed, fold): validation and test metrics
    history/                  training and validation loss per epoch
    preds/<exp>_s<seed>.csv   per-sample predictions:
        part = "val"            each training sample once, from the model that did not see it
        part = "test_fold<k>"   test set predicted by the fold-k model
        part = "test_ensemble"  test set, probabilities averaged over the five fold models
"""
import argparse
import csv
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from metrics import compute, task_frame

ROOT = Path(__file__).resolve().parents[1]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
FIELDS = ["experiment", "variant", "seed", "fold", "balanced_accuracy", "macro_f1", "auroc", "sens_SR", "sens_AE",
          "val_balanced_accuracy", "val_macro_f1", "val_auroc", "val_loss",
          "model", "task", "img", "best_epoch", "seconds"]


def available_models():
    return sorted(p.parent.name for p in (ROOT / "models").glob("*/model.py"))


def load_spec(name):
    """Import models/<name>/model.py."""
    path = ROOT / "models" / name / "model.py"
    if not path.exists():
        raise SystemExit("Unknown model %r. Available: %s" % (name, ", ".join(available_models())))
    module_spec = importlib.util.spec_from_file_location("model_" + name, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def load_images(df, root, size, roi=None):
    """All crops resized to size x size, kept in memory as uint8 (N, 1, H, W).

    roi = (x0, y0, x1, y1) as fractions of the crop keeps only that region.
    """
    out = torch.empty((len(df), 1, size, size), dtype=torch.uint8)
    for i, rel in enumerate(df["crop_path"]):
        im = Image.open(root / rel).convert("L")
        if roi:
            w, h = im.size
            im = im.crop((int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)))
        im = im.resize((size, size), Image.BICUBIC)
        out[i, 0] = torch.from_numpy(np.asarray(im).copy())
    return out


def augment(x):
    """Small affine jitter plus brightness and contrast. x: float (B,1,H,W) in 0..1.

    No horizontal flip: every crop was already mirrored to one orientation.
    """
    b = x.shape[0]
    dev = x.device
    angle = (torch.rand(b, device=dev) * 2 - 1) * np.deg2rad(10)
    scale = 1 + (torch.rand(b, device=dev) * 2 - 1) * 0.10
    shift = (torch.rand(b, 2, device=dev) * 2 - 1) * 0.10  # 5% of the image on each side
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1),
                         torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    contrast = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.2
    brightness = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.1
    mean = x.mean(dim=(2, 3), keepdim=True)
    return ((x - mean) * contrast + mean + brightness).clamp(0, 1)


def prepare(x, device, train):
    x = x.to(device, non_blocking=True).float() / 255
    if train:
        x = augment(x)
    return (x.expand(-1, 3, -1, -1) - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def predict(model, images, idx, device, batch):
    model.eval()
    out = []
    for i in range(0, len(idx), batch):
        x = prepare(images[idx[i:i + batch]], device, train=False)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            out.append(model(x).float().cpu())
    return torch.cat(out)



def finetune(spec, args, images, y, tr, va, te, n_classes, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = spec.build(n_classes, args.img).to(device)
    lr = args.lr or spec.LR
    opt = torch.optim.AdamW(spec.param_groups(model, lr), weight_decay=0.05)
    steps = int(np.ceil(len(tr) / args.batch))
    total, warm = args.epochs * steps, 5 * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    counts = np.bincount(y[tr], minlength=n_classes)
    weight = torch.tensor(len(tr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float)
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device))
    val_loss_fn = nn.CrossEntropyLoss(weight=weight)  # same class weights, so rare classes count in selection
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    yt = torch.from_numpy(y)

    rng = np.random.default_rng(seed)
    best = {"loss": float("inf"), "epoch": 0, "state": None}
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(tr)
        running, seen = 0.0, 0
        for i in range(0, len(order) - (len(order) % args.batch == 1), args.batch):  # avoid a batch of one
            b = order[i:i + args.batch]
            x = prepare(images[b], device, train=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                loss = loss_fn(model(x).float(), yt[b].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * len(b)
            seen += len(b)
        val_logits = predict(model, images, va, device, args.batch * 2)
        val_loss = val_loss_fn(val_logits, yt[va]).item()
        history.append((epoch, running / max(1, seen), val_loss))
        if epoch > 5 and val_loss < best["loss"] - 1e-4:  # ignore the warm-up epochs
            best = {"loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif best["state"] is not None and epoch - best["epoch"] >= args.patience:
            break
    if best["state"] is None:  # run shorter than the warm-up: keep the last epoch
        best = {"loss": val_loss, "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    prob_va = predict(model, images, va, device, args.batch * 2).softmax(1).numpy()
    prob_te = predict(model, images, te, device, args.batch * 2).softmax(1).numpy()
    if args.save_ckpt:
        path = Path(args.out) / "ckpt"
        path.mkdir(parents=True, exist_ok=True)
        torch.save(best["state"], path / ("%s_s%d_f%d.pt" % (args.tag, seed, args._fold)))
    return prob_va, prob_te, best["epoch"], best["loss"], history


def probe(spec, feats, y, tr, va, te, n_classes):
    scaler = StandardScaler().fit(feats[tr])
    f = scaler.transform(feats)
    best = (float("inf"), None)
    for c in spec.C_GRID:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000).fit(f[tr], y[tr])
        loss = log_loss(y[va], clf.predict_proba(f[va]), labels=range(n_classes))
        if loss < best[0]:
            best = (loss, clf)
    return best[1].predict_proba(f[va]), best[1].predict_proba(f[te]), 0, best[0], []


def run_holdout(spec, argv=None):
    """Command-line entry point of every models/<name>/train.py."""
    ap = argparse.ArgumentParser(description="Train %s with the hold-out protocol." % spec.NAME)
    ap.add_argument("--exp", required=True, help="experiment ID from the plan, e.g. E2.2b")
    ap.add_argument("--variant", default="")
    ap.add_argument("--task", required=True, choices=["a", "b", "c"])
    ap.add_argument("--labels", default="data/processed/labels.csv")
    ap.add_argument("--out", default="runs_holdout")
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--roi", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--save-ckpt", action="store_true")
    args = ap.parse_args(argv)
    args.tag = args.exp + ("_" + args.variant if args.variant else "")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = pd.read_csv(args.labels)
    if "split" not in labels.columns:
        raise SystemExit("labels.csv has no split column: run src/make_split.py first")
    df, classes = task_frame(labels, args.task)
    y = df["y"].to_numpy()
    is_test = (df["split"] == "test").to_numpy()
    cv = df["cv_fold"].to_numpy()
    te = np.flatnonzero(is_test)
    folds = args.folds if args.folds is not None else sorted(set(cv[~is_test]))
    images = load_images(df, Path(args.labels).parent, args.img, args.roi)
    print("%s  model=%s task=%s  n=%d  classes=%s  img=%d  device=%s" % (args.tag, spec.NAME, args.task, len(df), classes, args.img, device), flush=True)
    print("  train %d (5 folds), test %d" % ((~is_test).sum(), is_test.sum()), flush=True)

    feats = None
    if spec.KIND == "probe":
        model = spec.build(len(classes), args.img)
        feats = predict(model.to(device), images, np.arange(len(df)), device, 32).numpy()
        del model

    out = Path(args.out)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    (out / "history").mkdir(parents=True, exist_ok=True)
    results = out / "results.csv"
    cols = ["p_" + c for c in classes]
    base = df[["sample_id", "case_id", "split", "cv_fold", "source_res", "label"]].copy()
    base["y_true"] = [classes[i] for i in y]

    for seed in ([0] if spec.KIND == "probe" else args.seeds):  # a probe does not depend on the seed
        parts, test_probs = [], []
        for k in folds:
            args._fold = k
            va = np.flatnonzero(~is_test & (cv == k))
            tr = np.flatnonzero(~is_test & (cv != k))
            start = time.time()
            if spec.KIND == "probe":
                p_va, p_te, epoch, vloss, history = probe(spec, feats, y, tr, va, te, len(classes))
            else:
                p_va, p_te, epoch, vloss, history = finetune(spec, args, images, y, tr, va, te, len(classes), device, seed)
            test_probs.append(p_te)
            mv, mt = compute(y[va], p_va, classes), compute(y[te], p_te, classes)
            row = {"experiment": args.exp, "variant": args.variant, "seed": seed, "fold": k, **mt,
                   "val_balanced_accuracy": mv["balanced_accuracy"], "val_macro_f1": mv["macro_f1"],
                   "val_auroc": mv["auroc"], "val_loss": vloss, "model": spec.NAME, "task": args.task,
                   "img": args.img, "best_epoch": epoch, "seconds": round(time.time() - start)}
            new_file = not results.exists()
            with open(results, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new_file:
                    w.writeheader()
                w.writerow(row)
            if history:
                pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss"]).to_csv(
                    out / "history" / ("%s_s%d_f%d.csv" % (args.tag, seed, k)), index=False)
            for name, idx, prob in (("val", va, p_va), ("test_fold%d" % k, te, p_te)):
                part = base.iloc[idx].copy()
                part.insert(0, "part", name)
                part["model_fold"] = k
                part["y_pred"] = [classes[i] for i in prob.argmax(1)]
                part[cols] = prob
                parts.append(part)
            print("  seed %d fold %d  val: macro_f1 %.3f bal_acc %.3f | test: macro_f1 %.3f bal_acc %.3f auroc %.3f  (epoch %d, %ds)"
                  % (seed, k, mv["macro_f1"], mv["balanced_accuracy"], mt["macro_f1"], mt["balanced_accuracy"],
                     mt["auroc"], epoch, row["seconds"]), flush=True)
        if len(test_probs) == len(set(cv[~is_test])):
            prob = np.mean(test_probs, axis=0)
            part = base.iloc[te].copy()
            part.insert(0, "part", "test_ensemble")
            part["model_fold"] = -1
            part["y_pred"] = [classes[i] for i in prob.argmax(1)]
            part[cols] = prob
            parts.append(part)
            m = compute(y[te], prob, classes)
            print("  seed %d test, 5-fold ensemble: macro_f1 %.3f  bal_acc %.3f  auroc %.3f"
                  % (seed, m["macro_f1"], m["balanced_accuracy"], m["auroc"]), flush=True)
        pd.concat(parts).to_csv(out / "preds" / ("%s_s%d.csv" % (args.tag, seed)), index=False)

"""Earlier protocol: 5-fold cross-validation on all data, with no separate test set.

Kept for the exploratory runs. New experiments use models/<name>/train.py.

For every (seed, test fold) the next fold is used for validation (early
stopping and model selection) and the remaining folds for training. Metrics on
the test fold are appended to <out>/results.csv and the out-of-fold
probabilities to <out>/oof/.

Usage:
    python src/train_cv.py --exp E2.2a --model resnet50 --task a
    python src/train_cv.py --exp E2.4b --model dinov3_lora --task b --seeds 0 1 2
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from engine import available_models, load_images, load_spec, predict, prepare
from metrics import auroc, compute, task_frame

FIELDS = ["experiment", "variant", "seed", "fold", "balanced_accuracy", "macro_f1", "auroc",
          "sens_SR", "sens_AE", "model", "task", "img", "best_epoch", "val_score", "seconds"]

def select_score(y, prob, classes):
    """Model-selection score on the validation fold: AUROC, falling back to macro-F1."""
    score = auroc(y, prob)
    return compute(y, prob, classes)["macro_f1"] if np.isnan(score) else score


def run_finetune(spec, args, images, y, tr, va, te, classes, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = spec.build(len(classes), args.img).to(device)
    lr = args.lr or spec.LR
    opt = torch.optim.AdamW(spec.param_groups(model, lr), weight_decay=0.05)
    steps = int(np.ceil(len(tr) / args.batch))
    total, warm = args.epochs * steps, 5 * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    counts = np.bincount(y[tr], minlength=len(classes))
    weight = torch.tensor(len(tr) / (len(classes) * np.maximum(counts, 1)), dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    yt = torch.from_numpy(y)

    rng = np.random.default_rng(seed)
    best = {"score": -1.0, "epoch": 0, "state": None}
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(tr)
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
        if va is None:  # fixed schedule: keep the last epoch
            best = {"score": float("nan"), "epoch": epoch, "state": None}
            continue
        prob = predict(model, images, va, device, args.batch * 2).softmax(1).numpy()
        score = select_score(y[va], prob, classes)
        if score > best["score"] + 1e-4:
            best = {"score": score, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= args.patience:
            break
    if best["state"] is None:
        best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if args.save_ckpt else None
    else:
        model.load_state_dict(best["state"])
    prob = predict(model, images, te, device, args.batch * 2).softmax(1).numpy()
    if args.save_ckpt:
        path = Path(args.out) / "ckpt"
        path.mkdir(parents=True, exist_ok=True)
        torch.save(best["state"], path / ("%s_s%d_f%d.pt" % (args.exp, seed, args._fold)))
    return prob, best["epoch"], best["score"]


def run_probe(args, feats, y, tr, va, te, classes):
    scaler = StandardScaler().fit(feats[tr])
    f = scaler.transform(feats)
    best = (-1.0, None)
    for c in (0.001, 0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000).fit(f[tr], y[tr])
        score = select_score(y[va], clf.predict_proba(f[va]), classes)
        if score > best[0]:
            best = (score, clf)
    return best[1].predict_proba(f[te]), 0, best[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment ID from the plan, e.g. E2.2a")
    ap.add_argument("--variant", default="")
    ap.add_argument("--model", required=True, choices=available_models())
    ap.add_argument("--task", required=True, choices=["a", "b", "c", "source"])
    ap.add_argument("--labels", default="data/processed/labels.csv")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--roi", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="keep only this region of each crop, as fractions (canine region: 0.42 0.10 1.0 0.62)")
    ap.add_argument("--fixed-epochs", action="store_true",
                    help="train for exactly --epochs on train+validation folds, with no early stopping")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = pd.read_csv(args.labels)
    df, classes = task_frame(labels, args.task)
    y = df["y"].to_numpy()
    fold = df["fold"].to_numpy()
    n_folds = int(labels["fold"].max()) + 1
    images = load_images(df, Path(args.labels).parent, args.img, args.roi)
    spec = load_spec(args.model)
    mode = spec.KIND
    print("%s  model=%s task=%s  n=%d  classes=%s  img=%d  device=%s"
          % (args.exp, args.model, args.task, len(df), classes, args.img, device), flush=True)

    feats = None
    if mode == "probe":  # frozen features are the same for every fold and seed
        model = spec.build(len(classes), args.img)
        feats = predict(model.to(device), images, np.arange(len(df)), device, 32).numpy()
        del model

    out = Path(args.out)
    (out / "oof").mkdir(parents=True, exist_ok=True)
    results = out / "results.csv"
    new_file = not results.exists()
    seeds = [0] if mode == "probe" else args.seeds  # the probe is deterministic
    for seed in seeds:
        oof = np.full((len(df), len(classes)), np.nan)
        for k in (args.folds if args.folds is not None else range(n_folds)):
            args._fold = k
            te = np.flatnonzero(fold == k)
            va = np.flatnonzero(fold == (k + 1) % n_folds)
            tr = np.flatnonzero((fold != k) & (fold != (k + 1) % n_folds))
            if args.fixed_epochs and mode != "probe":
                tr, va = np.concatenate([tr, va]), None
            start = time.time()
            if mode == "probe":
                prob, epoch, val = run_probe(args, feats, y, tr, va, te, classes)
            else:
                prob, epoch, val = run_finetune(spec, args, images, y, tr, va, te, classes, device, seed)
            oof[te] = prob
            m = compute(y[te], prob, classes)
            row = {"experiment": args.exp, "variant": args.variant, "seed": seed, "fold": k, **m,
                   "model": args.model, "task": args.task, "img": args.img, "best_epoch": epoch,
                   "val_score": val, "seconds": round(time.time() - start)}
            with open(results, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new_file:
                    w.writeheader()
                    new_file = False
                w.writerow(row)
            print("  seed %d fold %d  bal_acc %.3f  macro_f1 %.3f  auroc %.3f  (epoch %d, %ds)"
                  % (seed, k, m["balanced_accuracy"], m["macro_f1"], m["auroc"], epoch, row["seconds"]), flush=True)
        pred = df[["sample_id", "case_id", "fold", "source_res", "y"]].copy()
        for i, c in enumerate(classes):
            pred["p_" + c] = oof[:, i]
        tag = "%s%s_s%d" % (args.exp, "_" + args.variant if args.variant else "", seed)
        pred.to_csv(out / "oof" / (tag + ".csv"), index=False)
        done = ~np.isnan(oof[:, 0])
        if done.all():
            m = compute(y, oof, classes)
            print("  seed %d pooled  bal_acc %.3f  macro_f1 %.3f  auroc %.3f"
                  % (seed, m["balanced_accuracy"], m["macro_f1"], m["auroc"]), flush=True)


if __name__ == "__main__":
    main()

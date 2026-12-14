"""Train with the hold-out protocol.

Data: labels.csv with the columns written by make_split.py.
    split == "test"   20% of patients, never used for training or model selection
    split == "train"  80% of patients, divided into 5 folds (cv_fold)

For every seed ("retrain") and every fold k:
    train on the other four folds, validate on fold k (early stopping by
    validation loss), then predict the validation fold and the test set.

Outputs under <out>/:
    results.csv          one row per (experiment, seed, fold): validation and test metrics
    preds/<exp>_s<seed>.csv   per-sample predictions:
        part = "val"            each training sample once, predicted by the model that did not see it
        part = "test_fold<k>"   test set predicted by the fold-k model
        part = "test_ensemble"  test set, probabilities averaged over the five fold models

Usage:
    python src/train_holdout.py --exp H1.2b --model resnet50 --task b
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
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from metrics import compute, task_frame
from train import MODELS, build, load_images, param_groups, predict, prepare

FIELDS = ["experiment", "variant", "seed", "fold", "balanced_accuracy", "macro_f1", "auroc", "sens_SR", "sens_AE",
          "val_balanced_accuracy", "val_macro_f1", "val_auroc", "val_loss",
          "model", "task", "img", "best_epoch", "seconds"]


def finetune(args, images, y, tr, va, te, n_classes, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, mode = build(args.model, n_classes, args.img)
    model.to(device)
    lr = args.lr or (2e-4 if mode == "lora" else 1e-4)
    opt = torch.optim.AdamW(param_groups(model, mode, lr), weight_decay=0.05)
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
    model.load_state_dict(best["state"])
    prob_va = predict(model, images, va, device, args.batch * 2).softmax(1).numpy()
    prob_te = predict(model, images, te, device, args.batch * 2).softmax(1).numpy()
    if args.save_ckpt:
        path = Path(args.out) / "ckpt"
        path.mkdir(parents=True, exist_ok=True)
        torch.save(best["state"], path / ("%s_s%d_f%d.pt" % (args.tag, seed, args._fold)))
    return prob_va, prob_te, best["epoch"], best["loss"], history


def probe(feats, y, tr, va, te, n_classes):
    scaler = StandardScaler().fit(feats[tr])
    f = scaler.transform(feats)
    best = (float("inf"), None)
    for c in (0.001, 0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000).fit(f[tr], y[tr])
        loss = log_loss(y[va], clf.predict_proba(f[va]), labels=range(n_classes))
        if loss < best[0]:
            best = (loss, clf)
    return best[1].predict_proba(f[va]), best[1].predict_proba(f[te]), 0, best[0], []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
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
    args = ap.parse_args()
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
    mode = MODELS[args.model][1]
    print("%s  model=%s task=%s  n=%d  classes=%s  img=%d  device=%s" % (args.tag, args.model, args.task, len(df), classes, args.img, device), flush=True)
    print("  train %d (5 folds), test %d" % ((~is_test).sum(), is_test.sum()), flush=True)

    feats = None
    if mode == "probe":
        model, _ = build(args.model, len(classes), args.img)
        feats = predict(model.to(device), images, np.arange(len(df)), device, 32).numpy()
        del model

    out = Path(args.out)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    (out / "history").mkdir(parents=True, exist_ok=True)
    results = out / "results.csv"
    cols = ["p_" + c for c in classes]
    base = df[["sample_id", "case_id", "split", "cv_fold", "source_res", "label"]].copy()
    base["y_true"] = [classes[i] for i in y]

    for seed in ([0] if mode == "probe" else args.seeds):
        parts, test_probs = [], []
        for k in folds:
            args._fold = k
            va = np.flatnonzero(~is_test & (cv == k))
            tr = np.flatnonzero(~is_test & (cv != k))
            start = time.time()
            if mode == "probe":
                p_va, p_te, epoch, vloss, history = probe(feats, y, tr, va, te, len(classes))
            else:
                p_va, p_te, epoch, vloss, history = finetune(args, images, y, tr, va, te, len(classes), device, seed)
            test_probs.append(p_te)
            mv, mt = compute(y[va], p_va, classes), compute(y[te], p_te, classes)
            row = {"experiment": args.exp, "variant": args.variant, "seed": seed, "fold": k, **mt,
                   "val_balanced_accuracy": mv["balanced_accuracy"], "val_macro_f1": mv["macro_f1"],
                   "val_auroc": mv["auroc"], "val_loss": vloss, "model": args.model, "task": args.task,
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


if __name__ == "__main__":
    main()

"""Summarise finished runs from <out>/results.csv and <out>/oof/.

Per experiment: mean and SD of the per-fold metrics, then metrics on the
out-of-fold predictions pooled over folds (probabilities averaged over seeds)
with a patient-level bootstrap CI, and AUROC by image source.

Usage: python src/summarize.py [--out runs]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import TASKS, auroc, bootstrap_ci, compute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = Path(args.out)
    res = pd.read_csv(out / "results.csv")
    rows = []
    for (exp, variant), g in res.groupby(["experiment", res["variant"].fillna("")]):
        task = g["task"].iloc[0]
        classes = TASKS[task]
        tag = exp + ("_" + variant if variant else "")
        files = sorted((out / "oof").glob(tag + "_s*.csv"))
        frames = [pd.read_csv(f) for f in files]
        frames = [f for f in frames if not f[["p_" + c for c in classes]].isna().any().any()]
        row = {"experiment": exp, "variant": variant, "model": g["model"].iloc[0], "task": task,
               "runs": len(g), "seeds_complete": len(frames),
               "fold_auroc_mean": g["auroc"].mean(), "fold_auroc_sd": g["auroc"].std(),
               "fold_bal_acc_mean": g["balanced_accuracy"].mean(), "fold_macro_f1_mean": g["macro_f1"].mean()}
        if frames:
            base = frames[0]
            prob = np.mean([f[["p_" + c for c in classes]].to_numpy() for f in frames], axis=0)
            m = compute(base["y"], prob, classes)
            ci = bootstrap_ci(base["y"], prob, base["case_id"], classes, n=1000)
            row.update({"pooled_auroc": m["auroc"], "auroc_lo": ci["auroc"][0], "auroc_hi": ci["auroc"][1],
                        "pooled_bal_acc": m["balanced_accuracy"], "pooled_macro_f1": m["macro_f1"],
                        "sens_SR": m["sens_SR"], "sens_AE": m["sens_AE"]})
            for src in ("high", "low"):
                sel = (base["source_res"] == src).to_numpy()
                row["auroc_" + src] = auroc(base["y"][sel], prob[sel]) if sel.any() else float("nan")
        rows.append(row)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(out / "summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

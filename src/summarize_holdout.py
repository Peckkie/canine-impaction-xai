"""Summarise hold-out experiments from <out>/results.csv and <out>/preds/.

Final test prediction of an experiment = probabilities averaged over the five
fold models and over all finished seeds. Writes:
    summary.csv            one row per experiment: test and validation metrics with 95% CI
    per_class.csv          precision, sensitivity, specificity and F1 per class (test set)
    confusion.csv          test-set confusion matrix, long format
    test_predictions.csv   true class, predicted class and probabilities per test sample

Usage: python src/summarize_holdout.py [--out runs_holdout]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from metrics import TASKS, bootstrap_ci, compute


def averaged(frames, part, cols):
    """Mean probability per sample over seeds for one part of the prediction files."""
    sel = [f[f["part"] == part].set_index("sample_id") for f in frames]
    sel = [s for s in sel if len(s)]
    if not sel:
        return None, None
    base = sel[0]
    prob = np.mean([s.loc[base.index, cols].to_numpy() for s in sel], axis=0)
    return base, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_holdout")
    args = ap.parse_args()
    out = Path(args.out)
    res = pd.read_csv(out / "results.csv")
    summary, per_class, confusion, predictions = [], [], [], []
    for (exp, variant), g in res.groupby(["experiment", res["variant"].fillna("")]):
        task = g["task"].iloc[0]
        classes = TASKS[task]
        cols = ["p_" + c for c in classes]
        index = {c: i for i, c in enumerate(classes)}
        tag = exp + ("_" + variant if variant else "")
        frames = [pd.read_csv(f) for f in sorted((out / "preds").glob(tag + "_s*.csv"))]
        frames = [f for f in frames if (f["part"] == "test_ensemble").any()]  # seeds with all five folds
        row = {"experiment": exp, "variant": variant, "model": g["model"].iloc[0], "task": task,
               "runs": len(g), "seeds_complete": len(frames),
               "fold_test_macro_f1_mean": g["macro_f1"].mean(), "fold_test_macro_f1_sd": g["macro_f1"].std(),
               "fold_val_macro_f1_mean": g["val_macro_f1"].mean(), "mean_best_epoch": g["best_epoch"].mean()}
        if frames:
            for part, prefix in (("test_ensemble", "test"), ("val", "val")):
                base, prob = averaged(frames, part, cols)
                y = base["y_true"].map(index).to_numpy()
                m = compute(y, prob, classes)
                ci = bootstrap_ci(y, prob, base["case_id"].to_numpy(), classes, n=1000)
                row.update({prefix + "_n": len(y), prefix + "_accuracy": accuracy_score(y, prob.argmax(1)),
                            prefix + "_balanced_accuracy": m["balanced_accuracy"],
                            prefix + "_bal_acc_lo": ci["balanced_accuracy"][0], prefix + "_bal_acc_hi": ci["balanced_accuracy"][1],
                            prefix + "_macro_f1": m["macro_f1"],
                            prefix + "_f1_lo": ci["macro_f1"][0], prefix + "_f1_hi": ci["macro_f1"][1],
                            prefix + "_auroc": m["auroc"],
                            prefix + "_auroc_lo": ci["auroc"][0], prefix + "_auroc_hi": ci["auroc"][1]})
                if "AE" in classes and "SR" in classes:  # can the model rank AE against SR among impacted sides?
                    imp = np.isin(y, [index["AE"], index["SR"]])
                    score = prob[imp, index["SR"]] / (prob[imp, index["AE"]] + prob[imp, index["SR"]] + 1e-9)
                    row[prefix + "_auroc_AE_vs_SR"] = roc_auc_score(y[imp] == index["SR"], score)
                if part != "test_ensemble":
                    continue
                pred = prob.argmax(1)
                cm = confusion_matrix(y, pred, labels=range(len(classes)))
                for i, c in enumerate(classes):
                    tp, fn, fp = cm[i, i], cm[i].sum() - cm[i, i], cm[:, i].sum() - cm[i, i]
                    tn = cm.sum() - tp - fn - fp
                    prec = tp / (tp + fp) if tp + fp else float("nan")
                    sens = tp / (tp + fn) if tp + fn else float("nan")
                    per_class.append({"experiment": exp, "variant": variant, "class": c, "support": int(tp + fn),
                                      "precision": prec, "sensitivity": sens,
                                      "specificity": tn / (tn + fp) if tn + fp else float("nan"),
                                      "f1": 2 * prec * sens / (prec + sens) if prec + sens else 0.0})
                    for j, d in enumerate(classes):
                        confusion.append({"experiment": exp, "variant": variant, "true": c, "predicted": d, "count": int(cm[i, j])})
                p = base.reset_index()[["sample_id", "case_id", "source_res", "y_true"]].copy()
                p.insert(0, "experiment", tag)
                p["y_pred"] = [classes[i] for i in pred]
                p["correct"] = (p["y_true"] == p["y_pred"]).astype(int)
                for i, c in enumerate(classes):
                    p["p_" + c] = prob[:, i]
                predictions.append(p)
        summary.append(row)
    table = pd.DataFrame(summary).round(3)
    table.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per_class).round(3).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(confusion).to_csv(out / "confusion.csv", index=False)
    if predictions:
        pd.concat(predictions).round(4).to_csv(out / "test_predictions.csv", index=False)
    show = [c for c in ["experiment", "variant", "model", "runs", "seeds_complete", "test_n", "test_macro_f1", "test_f1_lo",
                        "test_f1_hi", "test_balanced_accuracy", "test_accuracy", "test_auroc", "test_auroc_AE_vs_SR",
                        "val_macro_f1", "val_balanced_accuracy", "val_auroc_AE_vs_SR"] if c in table.columns]
    print(table[show].to_string(index=False))
    if per_class:
        print("\nPer class on the test set:\n%s" % pd.DataFrame(per_class).round(3).to_string(index=False))
        cm = pd.DataFrame(confusion)
        for (exp, variant), g in cm.groupby(["experiment", "variant"]):
            print("\nConfusion matrix, %s %s (rows = true, columns = predicted)" % (exp, variant))
            print(g.pivot(index="true", columns="predicted", values="count").to_string())


if __name__ == "__main__":
    main()

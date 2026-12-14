"""Phase 0 audit and phase 1 baselines that do not use images.

E0.1  sample counts by class, image source and fold
E0.2  association between treatment label and image source (chi-square)
E1.1  sum-score rule: alpha + sector + vertical >= 7 -> SR
E1.2  logistic regression on the three clinician scores, age and sex

Usage: python src/baselines.py [--labels data/processed/labels.csv] [--out runs]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import bootstrap_ci, compute, task_frame

FIELDS = ["experiment", "variant", "seed", "fold", "balanced_accuracy", "macro_f1", "auroc", "sens_SR", "sens_AE"]


def report(name, df, prob, classes, rows):
    for fold in sorted(df["fold"].unique()):
        m = df["fold"] == fold
        rows.append({"experiment": name, "variant": "", "seed": 0, "fold": fold,
                     **compute(df.loc[m, "y"], prob[m.values], classes)})
    pooled = compute(df["y"], prob, classes)
    ci = bootstrap_ci(df["y"], prob, df["case_id"], classes)
    print("\n%s  pooled over folds (95%% CI, patient bootstrap)" % name)
    for k in ("balanced_accuracy", "macro_f1", "auroc"):
        print("  %-18s %.3f  (%.3f-%.3f)" % (k, pooled[k], ci[k][0], ci[k][1]))
    print("  sens_SR %.3f  sens_AE %.3f" % (pooled["sens_SR"], pooled["sens_AE"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/processed/labels.csv")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    labels = pd.read_csv(args.labels)
    used = labels[labels["use"] == 1]

    print("E0.1  usable samples by fold, class and image source")
    print(pd.crosstab(used["fold"], [used["label"], used["source_res"]], margins=True).to_string())

    df, classes = task_frame(labels, "a")
    table = pd.crosstab(df["label"], df["source_res"])
    chi2, p, dof, _ = chi2_contingency(table)
    print("\nE0.2  treatment label vs image source\n%s" % table.to_string())
    print("  share of low-resolution: AE %.1f%%, SR %.1f%%"
          % (100 * table.loc["AE", "low"] / table.loc["AE"].sum(), 100 * table.loc["SR", "low"] / table.loc["SR"].sum()))
    print("  chi-square %.3f, dof %d, p = %.3f" % (chi2, dof, p))

    rows = []
    # E1.1: the score sum is used as a ranking for AUROC and thresholded at 7.
    total = df[["alpha", "sector", "vertical"]].sum(axis=1).to_numpy(float)
    p_sr = (total - 3) / 6  # 3..9 -> 0..1, with 7 mapping above 0.5
    prob = np.column_stack([1 - p_sr, p_sr])
    prob[total >= 7] = np.column_stack([1 - np.maximum(p_sr, 0.51), np.maximum(p_sr, 0.51)])[total >= 7]
    report("E1.1", df, prob, classes, rows)

    # E1.2: fitted on the training folds only, evaluated on the held-out fold.
    X = df[["alpha", "sector", "vertical", "age"]].to_numpy(float)
    X = np.column_stack([X, (df["sex"] == "M").to_numpy(float)])
    prob = np.zeros((len(df), 2))
    for fold in sorted(df["fold"].unique()):
        test = (df["fold"] == fold).to_numpy()
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        model.fit(X[~test], df.loc[~test, "y"])
        prob[test] = model.predict_proba(X[test])
    report("E1.2", df, prob, classes, rows)
    full = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X, df["y"])
    coef = dict(zip(["alpha", "sector", "vertical", "age", "male"], full[-1].coef_[0].round(2)))
    print("  standardised coefficients toward SR (all data): %s" % coef)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows)[FIELDS].to_csv(out / "baselines.csv", index=False)
    print("\nPer-fold rows written to %s" % (out / "baselines.csv"))


if __name__ == "__main__":
    main()

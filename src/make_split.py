"""Hold-out split: 80% development / 20% test, then 5 folds inside the 80%.

The split is made per patient (both sides of one patient stay together) and is
stratified by the patient's class (Normal, AE, SR, or AE+SR) and image source.
Adds two columns to labels.csv:
    split    "train" or "test"
    cv_fold  0-4 for train rows, -1 for test rows

Usage: python src/make_split.py [--labels data/processed/labels.csv] [--seed 2026]
"""
import argparse

import pandas as pd

from prepare_data import assign_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/processed/labels.csv")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    df = pd.read_csv(args.labels, keep_default_na=False, na_values=[""])
    group = df["dup_group"].where(df["dup_group"].notna(), df["case_id"])
    strata = {}
    for gid, g in df.groupby(group):
        labels = sorted(set(g["label"]) - {"contralateral"})
        strata[gid] = "%s|%s" % ("+".join(labels), g["source_res"].iloc[0])

    # One group in every `parts` goes to test; with 0.2 that is every fifth patient per stratum.
    parts = round(1 / args.test_fraction)
    outer = assign_folds(strata, parts, args.seed)
    test_groups = {g for g, part in outer.items() if part == 0}
    inner = assign_folds({g: s for g, s in strata.items() if g not in test_groups}, args.folds, args.seed + 1)

    df["split"] = ["test" if g in test_groups else "train" for g in group]
    df["cv_fold"] = [inner.get(g, -1) for g in group]
    df.to_csv(args.labels, index=False)

    used = df[df["use"] == 1]
    print("Usable samples by split and class:")
    print(pd.crosstab(used["split"], used["label"], margins=True).to_string())
    print("\nPatients by split: %s" % used.groupby("split")["case_id"].nunique().to_dict())
    tr = used[used["split"] == "train"]
    print("\nTrain part, samples per CV fold:")
    print(pd.crosstab(tr["cv_fold"], tr["label"], margins=True).to_string())
    print("\nImage source by split (impacted sides):")
    imp = used[used["label"] != "Normal"]
    print(pd.crosstab([imp["split"], imp["label"]], imp["source_res"]).to_string())
    overlap = set(used.loc[used["split"] == "test", "case_id"]) & set(tr["case_id"])
    print("\nPatients in both train and test: %d" % len(overlap))


if __name__ == "__main__":
    main()

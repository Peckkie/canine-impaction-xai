"""Build the per-side dataset from raw panoramic radiographs.

Each panoramic image is split into the patient's right half (tooth 13) and
left half (tooth 23). Left halves are mirrored so every crop shows the canine
in the same orientation. One row per half is written to labels.csv.

Usage:
    python src/prepare_data.py
    python src/prepare_data.py --raw data/raw --out data/processed --height 768
"""
import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMPACTED_DIR = "Canine impacted cases"
NORMAL_DIR = "Normal cases"
# Panoramic images show the patient's right side on the image's left.
TOOTH_SIDE = {13: "R", 23: "L"}


def find_excel(raw):
    files = sorted(raw.glob("*.xlsx"))
    if len(files) != 1:
        raise SystemExit("Expected exactly one .xlsx in %s, found %d" % (raw, len(files)))
    return files[0]


def clean_sex(value):
    return value.strip().upper() if isinstance(value, str) else None


def read_impacted(xlsx):
    """One row per impacted tooth. The patient ID column (DN) is dropped."""
    df = pd.read_excel(xlsx, sheet_name="Canine impaction").iloc[:, :10]
    df.columns = ["case_id", "dn", "age", "sex", "imp13", "imp23",
                  "treatment", "alpha", "sector", "vertical"]
    df = df[df["treatment"].notna()].copy()
    # A bilateral case spans two rows; only the first carries id, age and sex.
    for col in ("case_id", "age", "sex"):
        df[col] = df[col].ffill()
    df["treatment"] = df["treatment"].str.strip()
    df["sex"] = df["sex"].map(clean_sex)

    both = df["imp13"].notna() & df["imp23"].notna()
    neither = df["imp13"].isna() & df["imp23"].isna()
    if both.any() or neither.any():
        raise SystemExit("Rows without exactly one of imp 13 / imp 23:\n%s"
                         % df[both | neither])
    df["tooth"] = np.where(df["imp13"].notna(), 13, 23)
    bad = sorted(set(df["treatment"]) - {"AE", "SR"})
    if bad:
        raise SystemExit("Unexpected treatment values: %s" % bad)
    return df[["case_id", "tooth", "treatment", "alpha", "sector", "vertical", "age", "sex"]]


def read_normal(xlsx):
    df = pd.read_excel(xlsx, sheet_name="Normal OPG").iloc[:, :4]
    df.columns = ["case_id", "dn", "age", "sex"]
    df = df[df["case_id"].notna()].copy()
    df["sex"] = df["sex"].map(clean_sex)
    return df[["case_id", "age", "sex"]]


def index_images(folder):
    return {p.stem: p for p in sorted(folder.iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg")}


def trim_borders(arr, std_max=4.0):
    """Strip flat black or white frames (screenshot borders, letterboxing)."""
    def flat(line):
        return line.std() < std_max and (line.mean() < 10 or line.mean() > 245)

    top, bottom, left, right = 0, arr.shape[0], 0, arr.shape[1]
    while bottom - top > 10 and flat(arr[top, left:right]):
        top += 1
    while bottom - top > 10 and flat(arr[bottom - 1, left:right]):
        bottom -= 1
    while right - left > 10 and flat(arr[top:bottom, left]):
        left += 1
    while right - left > 10 and flat(arr[top:bottom, right - 1]):
        right -= 1
    return arr[top:bottom, left:right]


def half_crops(path, overlap, height):
    """Return {tooth: PIL image} plus the original size and trimmed size."""
    img = Image.open(path).convert("L")
    arr = trim_borders(np.asarray(img))
    h, w = arr.shape
    cut = int(round(w * (0.5 + overlap)))
    halves = {
        13: arr[:, :cut],
        23: arr[:, w - cut:][:, ::-1],  # mirror so it matches the right half
    }
    out = {}
    for tooth, half in halves.items():
        im = Image.fromarray(np.ascontiguousarray(half))
        new_w = int(round(im.width * height / im.height))
        out[tooth] = im.resize((new_w, height), Image.LANCZOS)
    return out, img.size, (w, h)


def assign_folds(groups, n_folds, seed):
    """groups: {group_id: stratum}. Deal each stratum round-robin into folds."""
    by_stratum = defaultdict(list)
    for gid, stratum in groups.items():
        by_stratum[stratum].append(gid)
    rng = random.Random(seed)
    folds = {}
    offset = 0
    for stratum in sorted(by_stratum):
        members = sorted(by_stratum[stratum])
        rng.shuffle(members)
        for i, gid in enumerate(members):
            folds[gid] = (i + offset) % n_folds
        offset += len(members)  # keeps fold sizes even across strata
    return folds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--height", type=int, default=768, help="output crop height in pixels")
    ap.add_argument("--overlap", type=float, default=0.06,
                    help="fraction of image width each half extends past the midline")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    xlsx = find_excel(args.raw)
    impacted = read_impacted(xlsx)
    normal = read_normal(xlsx)
    images = {"impacted": index_images(args.raw / IMPACTED_DIR),
              "normal": index_images(args.raw / NORMAL_DIR)}

    # Byte-identical files listed under different case IDs cannot be trusted.
    by_hash = defaultdict(list)
    for group in images.values():
        for stem, path in group.items():
            by_hash[hashlib.md5(path.read_bytes()).hexdigest()].append(stem)
    dup_group = {}
    for stems in by_hash.values():
        if len(stems) > 1:
            for stem in stems:
                dup_group[stem] = "+".join(sorted(stems))

    tooth_label = {(r.case_id, r.tooth): r for r in impacted.itertuples()}
    case_info = {}
    for r in impacted.itertuples():
        case_info.setdefault(r.case_id, ("impacted", r.age, r.sex))
    for r in normal.itertuples():
        case_info[r.case_id] = ("normal", r.age, r.sex)

    crop_dir = args.out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_id in sorted(case_info):
        group, age, sex = case_info[case_id]
        path = images[group].get(case_id)
        if path is None:
            raise SystemExit("No image for %s" % case_id)
        crops, orig_size, trimmed_size = half_crops(path, args.overlap, args.height)
        for tooth, im in crops.items():
            sample_id = "%s_%d" % (case_id, tooth)
            im.save(crop_dir / (sample_id + ".png"))
            lab = tooth_label.get((case_id, tooth))
            if group == "normal":
                label = "Normal"
            elif lab is not None:
                label = lab.treatment
            else:
                label = "contralateral"  # non-impacted side of an impacted patient
            notes = []
            if label == "contralateral":
                notes.append("non-impacted side of impacted patient")
            if case_id in dup_group:
                notes.append("identical image file: " + dup_group[case_id])
            rows.append({
                "sample_id": sample_id,
                "case_id": case_id,
                "group": group,
                "tooth": tooth,
                "side": TOOTH_SIDE[tooth],
                "label": label,
                "alpha": getattr(lab, "alpha", None),
                "sector": getattr(lab, "sector", None),
                "vertical": getattr(lab, "vertical", None),
                "age": age,
                "sex": sex,
                "source_format": path.suffix.lower().lstrip("."),
                "source_width": orig_size[0],
                "source_height": orig_size[1],
                "trimmed": int(trimmed_size != orig_size),
                # Low-resolution files come from a different machine / export.
                "source_res": "low" if orig_size[1] < 1000 else "high",
                "dup_group": dup_group.get(case_id, ""),
                "use": int(label != "contralateral" and case_id not in dup_group),
                "note": "; ".join(notes),
                "crop_path": str(Path("crops") / (sample_id + ".png")),
            })
    df = pd.DataFrame(rows)

    # Folds are assigned per patient so both halves stay together. Cases that
    # share an image file are kept in one fold as well.
    strata = {}
    for case_id, g in df.groupby("case_id"):
        labels = sorted(set(g["label"]) - {"contralateral"})
        gid = dup_group.get(case_id, case_id)
        strata[gid] = "%s|%s" % ("+".join(labels), g["source_res"].iloc[0])
    folds = assign_folds(strata, args.folds, args.seed)
    df["fold"] = df["case_id"].map(lambda c: folds[dup_group.get(c, c)])

    for col in ("alpha", "sector", "vertical", "age"):
        df[col] = df[col].astype("Int64")
    df.to_csv(args.out / "labels.csv", index=False)

    used = df[df["use"] == 1]
    print("Wrote %d crops and %s" % (len(df), args.out / "labels.csv"))
    print("\nAll samples by label:\n%s" % df["label"].value_counts().to_string())
    print("\nUsable samples (use=1) per fold:\n%s"
          % pd.crosstab(used["fold"], used["label"], margins=True).to_string())
    print("\nUsable samples by source resolution:\n%s"
          % pd.crosstab(used["label"], used["source_res"]).to_string())
    if dup_group:
        print("\nExcluded, identical image under several case IDs: %s"
              % sorted(set(dup_group.values())))


if __name__ == "__main__":
    main()

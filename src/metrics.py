"""Metrics shared by the tabular baselines and the image models."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score

TASKS = {
    "a": ["AE", "SR"],                  # treatment decision, impacted sides only
    "b": ["Normal", "AE", "SR"],        # flat 3-class
    "c": ["Normal", "Impacted"],        # stage 1 of the hierarchical setup
    "source": ["high", "low"],          # image-source probe on impacted sides
}


def task_frame(df, task):
    """Return the usable rows for a task with an integer target column `y`."""
    df = df[df["use"] == 1].copy()
    classes = TASKS[task]
    if task == "a":
        df = df[df["label"].isin(classes)]
        names = df["label"]
    elif task == "b":
        names = df["label"]
    elif task == "c":
        names = df["label"].where(df["label"] == "Normal", "Impacted")
    elif task == "source":
        df = df[df["label"].isin(["AE", "SR"])]
        names = df["source_res"]
    else:
        raise ValueError(task)
    df["y"] = names.loc[df.index].map({c: i for i, c in enumerate(classes)}).astype(int)
    return df.reset_index(drop=True), classes


def auroc(y, prob):
    """Binary AUROC of the last class, or macro one-vs-rest for multi-class."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    if prob.shape[1] == 2:
        return roc_auc_score(y, prob[:, 1])
    if len(np.unique(y)) < prob.shape[1]:
        return float("nan")
    return roc_auc_score(y, prob, multi_class="ovr", average="macro")


def compute(y, prob, classes):
    y = np.asarray(y)
    pred = prob.argmax(1)
    out = {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=range(len(classes)), zero_division=0),
        "auroc": auroc(y, prob),
    }
    rec = recall_score(y, pred, average=None, labels=range(len(classes)), zero_division=0)
    for name in ("SR", "AE"):
        out["sens_" + name] = rec[classes.index(name)] if name in classes else float("nan")
    return out


def bootstrap_ci(y, prob, groups, classes, n=2000, seed=0):
    """95% CI by resampling patients (groups) with replacement."""
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y), np.asarray(groups)
    by_group = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    keys = list(by_group)
    stats = {"balanced_accuracy": [], "macro_f1": [], "auroc": []}
    for _ in range(n):
        idx = np.concatenate([by_group[k] for k in rng.choice(keys, len(keys))])
        m = compute(y[idx], prob[idx], classes)
        for k in stats:
            stats[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in stats.items()}

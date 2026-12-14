# canine-impaction-xai
Classification of impacted maxillary canines on panoramic radiographs (Normal / AE / SR) with SHAP-based explanation and automatic radiographic parameter extraction.

## Data preparation

Raw data is not part of this repository. Place it under `data/raw/`:

```
data/raw/
├── Canine impacted cases/   # panoramic radiographs, impNNN.png|jpg
├── Normal cases/            # panoramic radiographs, nNNN.jpg
└── <label sheet>.xlsx       # sheets "Canine impaction" and "Normal OPG"
```

Then run:

```bash
pip install -r requirements.txt
python src/prepare_data.py
```

This writes `data/processed/crops/` and `data/processed/labels.csv`. Each
radiograph is split into the patient's right half (tooth 13) and left half
(tooth 23); left halves are mirrored so all crops share one orientation.

`labels.csv` has one row per half:

| column | meaning |
|---|---|
| `label` | `Normal`, `AE`, `SR`, or `contralateral` (non-impacted side of an impacted patient) |
| `alpha`, `sector`, `vertical` | clinician scores 1–3 (impacted teeth only) |
| `use` | 1 = include in the default training set |
| `fold` | 5-fold split, assigned per patient |
| `source_res` | `low` / `high` resolution of the source file |
| `dup_group` | case IDs that share a byte-identical image file |

## Experiments

All scripts read `data/processed/labels.csv` and are run from the repository root.

### Tasks

| task | classes | samples |
|---|---|---|
| `a` | AE vs SR, impacted sides only | 145 |
| `b` | Normal / AE / SR | 545 |
| `c` | Normal vs impacted | 545 |

### Hold-out protocol (current)

```bash
python src/make_split.py                 # 80% train / 20% test per patient, then 5 folds inside train
python src/train_holdout.py --exp E2.3b --model convnext_tiny --task b
python src/summarize_holdout.py          # test metrics, per-class results, confusion matrix
```

For every retrain (seed) and fold, the model is trained on four folds, uses the
fifth for early stopping, and predicts the held-out test set. The final test
prediction averages the five fold models and all retrains.

Models: `resnet50`, `convnext_tiny`, `dinov3_lora`, `dinov3_probe`
(and `dinov2_lora`, `dinov2_probe`). Results are written to `runs_holdout/`:

| file | content |
|---|---|
| `results.csv` | validation and test metrics per run |
| `preds/` | per-sample true class, predicted class and probabilities |
| `history/` | training and validation loss per epoch |
| `summary.csv`, `per_class.csv`, `confusion.csv`, `test_predictions.csv` | written by `summarize_holdout.py` |

Main metrics for task `b` are macro-F1 and balanced accuracy, reported with a
95% patient-level bootstrap interval, plus per-class sensitivity and
specificity and the AUROC for separating AE from SR.

### Baselines without images

```bash
python src/baselines.py
```

Checks whether the treatment label is associated with the image source, then
predicts AE vs SR from the three clinician scores (sum-score rule and logistic
regression).

### Earlier cross-validation protocol

`src/train.py` and `src/summarize.py` run 5-fold cross-validation on all data
with no separate test set. They were used for exploratory runs, including the
`--roi` (canine-region crop) and `--fixed-epochs` options.

### Training monitor

```bash
python monitor/server.py --host user@training-machine
```

Serves a local dashboard on http://localhost:8765 that reads run status from
the training machine over SSH: GPU load, running jobs, results per retrain and
fold, and test metrics per experiment.

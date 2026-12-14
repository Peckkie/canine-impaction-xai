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

## Repository layout

```
models/                  one folder per model
├── resnet50/            model.py (what is specific to the model), train.py (entry point), README.md
├── convnext_tiny/
├── dinov3_lora/
└── dinov3_probe/
src/
├── prepare_data.py      raw radiographs -> per-side crops and labels.csv
├── make_split.py        80/20 hold-out split, 5 folds inside the training part
├── engine.py            training loop, data loading and outputs shared by all models
├── metrics.py           tasks, metrics, patient-level bootstrap
├── baselines.py         baselines that do not use images
├── summarize_holdout.py test-set report: metrics, per-class results, confusion matrix
├── train_cv.py          earlier 5-fold cross-validation protocol (exploratory runs)
└── summarize.py         summary for train_cv.py
scripts/run_holdout.sh   run every model on one task
monitor/                 local dashboard for following training over SSH
```

## Experiments

All commands are run from the repository root and read `data/processed/labels.csv`.

### Tasks

| task | classes | samples |
|---|---|---|
| `a` | AE vs SR, impacted sides only | 145 |
| `b` | Normal / AE / SR | 545 |
| `c` | Normal vs impacted | 545 |

### Hold-out protocol

```bash
python src/make_split.py                                   # 80% train / 20% test per patient, 5 folds inside train
python models/convnext_tiny/train.py --exp E2.3b --task b  # one model
bash scripts/run_holdout.sh b                              # or every model on task b
python src/summarize_holdout.py                            # test metrics, per-class results, confusion matrix
```

For every retrain (seed) and fold, the model is trained on four folds, uses the
fifth for early stopping, and predicts the held-out test set. The final test
prediction averages the five fold models and all retrains.

| model folder | what is trained |
|---|---|
| `models/resnet50` | ImageNet-pretrained ResNet-50, all weights |
| `models/convnext_tiny` | ImageNet-pretrained ConvNeXt-T, all weights |
| `models/dinov3_lora` | DINOv3 ViT-B/16 with LoRA (about 0.3% of the weights) |
| `models/dinov3_probe` | DINOv3 ViT-B/16 frozen, logistic regression on its features |

To add a model, create `models/<name>/` with a `model.py` that defines `NAME`,
`KIND`, `LR`, `build()` and `param_groups()`, and copy a `train.py` from another
folder.

Results are written to `runs_holdout/`:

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

```bash
python src/train_cv.py --exp E2.2a --model resnet50 --task a
```

Runs 5-fold cross-validation on all data with no separate test set. It was used
for exploratory runs, including the `--roi` (canine-region crop) and
`--fixed-epochs` options, and uses the same model folders.

### Training monitor

```bash
python monitor/server.py --host user@training-machine
```

Serves a local dashboard on http://localhost:8765 that reads run status from
the training machine over SSH: GPU load, running jobs, results per retrain and
fold, and test metrics per experiment.

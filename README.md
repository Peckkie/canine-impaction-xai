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

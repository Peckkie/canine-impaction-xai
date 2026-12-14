"""Train DINOv3 ViT-B/16 linear probe with the hold-out protocol.

Usage (from the repository root):
    python models/dinov3_probe/train.py --exp E2.1b --task b
    python models/dinov3_probe/train.py --exp E2.1b --task b --seeds 0 --folds 0   # one quick run

Model-specific code is in model.py next to this file. The training loop,
data loading and outputs are shared by all models: see src/engine.py.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import model as spec  # noqa: E402
from engine import run_holdout  # noqa: E402

if __name__ == "__main__":
    run_holdout(spec)

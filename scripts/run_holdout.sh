#!/bin/bash
# Run every model on one task with the hold-out protocol.
# One retrain (seed) of every model finishes before the next retrain starts.
#
# Usage: bash scripts/run_holdout.sh <task: a|b|c> [gpu index, default 0]
set -e
task=${1:?task a, b or c}
export CUDA_VISIBLE_DEVICES=${2:-0}
cd "$(dirname "$0")/.."

python models/dinov3_probe/train.py --exp E2.1$task --task $task
for seed in 0 1 2; do
  python models/resnet50/train.py      --exp E2.2$task --task $task --seeds $seed
  python models/convnext_tiny/train.py --exp E2.3$task --task $task --seeds $seed
  python models/dinov3_lora/train.py   --exp E2.4$task --task $task --seeds $seed
done
python src/summarize_holdout.py

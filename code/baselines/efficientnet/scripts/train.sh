#!/usr/bin/env bash
# EfficientNet-b0 3D baseline (full fine-tune). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/efficientnet}"
python -m efficientnet.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --model_name efficientnet-b0 \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

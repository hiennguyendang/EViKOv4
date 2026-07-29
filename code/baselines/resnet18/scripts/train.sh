#!/usr/bin/env bash
# ResNet-18 3D baseline (full fine-tune). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/resnet18}"
python -m resnet18.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --depth 18 \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

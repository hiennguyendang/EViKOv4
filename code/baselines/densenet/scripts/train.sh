#!/usr/bin/env bash
# DenseNet-121 3D baseline (full fine-tune). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/densenet}"
python -m densenet.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --depth 121 \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

#!/usr/bin/env bash
# Swin Transformer 3D (SwinUNETR/SuPreM) baseline (full fine-tune). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/swin}"
python -m swin.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

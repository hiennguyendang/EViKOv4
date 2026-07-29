#!/usr/bin/env bash
# DenseTransformer baseline (ViT-B 3D + Unified Dense Adapter, PEFT). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/densetransformer}"
python -m densetransformer.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

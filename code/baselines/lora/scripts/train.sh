#!/usr/bin/env bash
# ViT-B 3D + LoRA baseline (PEFT). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/lora}"
python -m lora.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --lora_r 4 --lora_alpha 4 \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

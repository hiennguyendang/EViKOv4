#!/usr/bin/env bash
# EviKo V3 "Ours (Old)" — ViT-B 3D frozen + Unified Dense Conv Adapter (CONCAT window).
# Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/eviko_v3}"
python -m eviko_v3.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --pretrained_path /network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

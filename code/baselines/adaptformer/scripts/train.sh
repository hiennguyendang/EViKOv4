#!/usr/bin/env bash
# AdaptFormer 3D (PEFT) baseline — freeze ViT, train adapter + head. Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/adaptformer}"
python -m adaptformer.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --pretrained_path /network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

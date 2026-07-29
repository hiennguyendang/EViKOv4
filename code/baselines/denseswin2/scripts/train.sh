#!/usr/bin/env bash
# DenseSwin2 baseline (Swin 3D đóng băng + Dense-Adapter, ablation_id=11). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/denseswin2}"
python -m denseswin2.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --pretrain_path /network-volume/hieupt-data/pretrained/supervised_suprem_swinunetr_2100.pth \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

#!/usr/bin/env bash
# EVP (Explicit Visual Prompting) 3D baseline (ViT-B backbone frozen, inflate in21k). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source /network-volume/hieupt-data/cvpt-venv/bin/activate 2>/dev/null || true
OUT="${1:-/network-volume/hieupt-data/evk/output/baselines/evp}"
python -m evp.train \
  --out_dir "$OUT" \
  --mode ordinal \
  --pretrained_path /network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth \
  --scale_factor 4 --input_type fft --freq_nums 0.25 \
  --epochs 30 --train_bs 8 --num_workers 8 \
  --early_stop_metric accuracy \
  "${@:2}"

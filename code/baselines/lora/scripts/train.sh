#!/usr/bin/env bash
# ViT-B 3D + LoRA baseline (PEFT). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source "${EVK_ROOT:-/network-volume/evk}/code/env_20gb.sh" 2>/dev/null || true
PY="${EVK_PYTHON:-/network-volume/evk/.venv/bin/python}"
OUT="${1:-${EVK_ROOT:-/network-volume/evk}/output/baselines/lora}"
"$PY" -m lora.train \
  --out_dir "$OUT" \
  --csv_path "${EVK_CSV:-/network-volume/data/unified_xray_mri_label.csv}" \
  --data_root "${EVK_DATA_ROOT:-/network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy/}" \
  --mode ordinal \
  --pretrained_path "${EVK_VITB:-/network-volume/pretrained/vit_base_patch16_224_in21k.pth}" \
  --lora_r 4 --lora_alpha 4 \
  --epochs 30 --train_bs 8 --num_workers 4 \
  --early_stop_metric accuracy \
  "${@:2}"

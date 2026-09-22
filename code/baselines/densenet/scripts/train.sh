#!/usr/bin/env bash
# DenseNet-121 3D baseline (full fine-tune). Chạy từ baselines/.
set -eu
cd "$(dirname "$0")/../.."          # -> baselines/
source "${EVK_ROOT:-/network-volume/evk}/code/env_20gb.sh" 2>/dev/null || true
PY="${EVK_PYTHON:-/network-volume/evk/.venv/bin/python}"
OUT="${1:-${EVK_ROOT:-/network-volume/evk}/output/baselines/densenet}"
"$PY" -m densenet.train \
  --out_dir "$OUT" \
  --csv_path "${EVK_CSV:-/network-volume/data/unified_xray_mri_label.csv}" \
  --data_root "${EVK_DATA_ROOT:-/network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy/}" \
  --mode ordinal \
  --depth 121 \
  --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 4 --seed 42 --amp \
  --early_stop_metric accuracy \
  "${@:2}"

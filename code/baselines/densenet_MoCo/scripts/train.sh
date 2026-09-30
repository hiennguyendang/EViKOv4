#!/usr/bin/env bash
# DenseNet-3D + MoCo v2 launcher. Run from any directory on the server.
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT="${EVK_ROOT:-/network-volume/evk}"
source "$ROOT/code/env_20gb.sh" 2>/dev/null || true
PY="${EVK_PYTHON:-$ROOT/.venv/bin/python}"
STAGE="${MOC_STAGE:-ssl}"
OUT="${1:-$ROOT/output/baselines/densenet_MoCo/$STAGE}"
if [[ $# -gt 0 ]]; then
  shift
fi

# EVK_TRAIN_CSV may point to a dedicated train.csv. EVK_CSV may point to a
# unified manifest; the Python preflight filters its subset column safely.
CSV="${EVK_TRAIN_CSV:-${EVK_CSV:-/network-volume/data/unified_xray_mri_label.csv}}"
DATA_ROOT="${EVK_DATA_ROOT:-/network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy/}"
EXTRA=()
if [[ -n "${EVK_VAL_CSV:-}" ]]; then EXTRA+=(--val_csv "$EVK_VAL_CSV"); fi
if [[ -n "${EVK_TEST_CSV:-}" ]]; then EXTRA+=(--test_csv "$EVK_TEST_CSV"); fi

exec "$PY" -m densenet_MoCo.train \
  --stage "$STAGE" \
  --out_dir "$OUT" \
  --csv_path "$CSV" \
  --data_root "$DATA_ROOT" \
  --epochs 30 \
  --train_bs 8 \
  --eval_bs 4 \
  --num_workers 8 \
  --seed 42 \
  --patience 10 \
  --min_epochs_before_early_stop 25 \
  --amp \
  "${EXTRA[@]}" \
  "$@"

#!/usr/bin/env bash
# One I-JEPA queue entry.  The caller supplies the output directory and seed;
# all other values are the migration protocol values unless explicitly passed.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/evk}"
OUT="${1:?usage: train.sh OUT_DIR [extra args]}"
shift

source "$ROOT/code/env_20gb.sh"
export PYTHONPATH="$ROOT/code:$ROOT/code/baselines${PYTHONPATH:+:$PYTHONPATH}"

exec "$EVK_PYTHON" -m ijepa.train \
  --out_dir "$OUT" \
  --pretrained_path "${EVK_IJEPA:-/network-volume/pretrained/mri_vit_base_R1_flip-3_ep300.pth.tar}" \
  --data_pipeline ijepa_r1 \
  --mode ordinal \
  --epochs 30 \
  --train_bs 8 \
  --eval_bs 4 \
  --num_workers 4 \
  --lr 1e-4 \
  --max_lr 3e-4 \
  --pct_start 0.2 \
  --patience 10 \
  --min_epochs_before_early_stop 25 \
  --grad_clip 1 \
  --weight_decay 0 \
  --focal_gamma 1.2 \
  --loss focal \
  --early_stop_metric accuracy \
  --amp \
  "$@"

#!/usr/bin/env bash
# Stage-2 attribution run. Launch only after adapter and DA-VPT winners are fixed by validation.
set -eu

: "${DAVPT_BASE_CHECKPOINT:?set DAVPT_BASE_CHECKPOINT to the selected adapter-only checkpoint}"
: "${DAVPT_WINNER_FLAGS:?set DAVPT_WINNER_FLAGS to the fixed winning DA-VPT flags}"
DAVPT_LOSS="${DAVPT_LOSS:-focal}"

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_frozen_adapter"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITB="/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"

test -f "$DAVPT_BASE_CHECKPOINT"
mkdir -p "$OUT"
cd "$CODE/baselines"

# shellcheck disable=SC2086 -- flags are an explicit operator-provided ablation vector.
PYTHONPATH="$SITE:$CODE/baselines" \
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
"$PYTHON" -m densetransformer.train \
  --csv_path "$CSV" --data_root "$DATA" --out_dir "$OUT/davpt_best_frozen_adapters" \
  --pretrained_path "$VITB" --mode ordinal --loss "$DAVPT_LOSS" \
  --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 \
  --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 \
  --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --seed 42 \
  --early_stop_metric accuracy --amp \
  --init_checkpoint "$DAVPT_BASE_CHECKPOINT" --freeze_adapters_for_prompt \
  $DAVPT_WINNER_FLAGS

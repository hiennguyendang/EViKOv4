#!/usr/bin/env bash
# Three-seed confirmation: static anchor, selected raw/DA anchor, selected ViaPT.
# Set EVK_CONFIRM_VIAPT_MODE and EVK_CONFIRM_VIAPT_MEMORY after validation gates.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/hungph-data/evk}"
PY="${EVK_PYTHON:-/network-volume/hungph-data/mri_venv/bin/python}"
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE="${EVK_PROTOCOL_SITE:-/network-volume/hungph-data/evk_runtime/protocol_site}"
CSV="${EVK_CSV:-/network-volume/hungph-data/data/unified_xray_mri_label.csv}"
DATA="${EVK_DATA_ROOT:-/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/}"
DINO="${EVK_DINO:-/network-volume/hungph-data/pretrained/3dino_vit_weights.pth}"
OUT_ROOT="${EVK_CONFIRM_OUT:-$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/final_confirmation_20260904}"
VIAPT_MODE="${EVK_CONFIRM_VIAPT_MODE:-c5}"
VIAPT_MEMORY="${EVK_CONFIRM_VIAPT_MEMORY:-full_output}"
ACTION="plan"

while (($#)); do
  case "$1" in
    --plan) ACTION="plan" ;;
    --execute) ACTION="execute" ;;
    -h|--help) echo "Usage: $0 [--plan|--execute]"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

common=(
  -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO"
  --csv_path "$CSV" --data_root "$DATA" --head softmax --loss focal
  --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4
  --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2
  --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16
  --vpt_len 5 --vpt_ctx densebus --vpt_pool attn --prompt_head_mode cls
  --no_vpt_share_up --viapt_pca_dim 128 --viapt_sample_mode fixed
)

run_one() {
  local family="$1" seed="$2" dir="$OUT_ROOT/${family}_s${seed}"
  local -a args=("${common[@]}")
  case "$family" in
    static)
      args+=(--use_vpt --vpt_mode context --vpt_base_mode semantic --viapt_mode static
             --viapt_memory none --viapt_phase_schedule one_phase --viapt_kl_beta 0) ;;
    raw_da)
      args+=(--use_vpt --vpt_mode raw --vpt_base_mode legacy --viapt_mode off
             --use_ml --ml_proxy raw --ml_beta .05 --ml_lambda .05 --ml_layers last1) ;;
    viapt)
      args+=(--use_vpt --vpt_mode context --vpt_base_mode semantic --viapt_mode "$VIAPT_MODE"
             --viapt_memory "$VIAPT_MEMORY" --viapt_phase_schedule one_phase --viapt_kl_beta 1e-4)
      if [[ "${EVK_CONFIRM_USE_DA:-0}" == 1 ]]; then
        args+=(--use_ml --ml_proxy base --ml_beta .05 --ml_lambda .05 --ml_layers last1
               --viapt_da_schedule always)
      fi ;;
    *) echo "unknown family=$family" >&2; return 2 ;;
  esac
  args+=(--seed "$seed" --out_dir "$dir")
  if [[ "$ACTION" == plan ]]; then
    printf '%s_s%s -> ' "$family" "$seed"
    printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" \
      PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$PY" "${args[@]}"
    printf '\n'
    return 0
  fi
  mkdir -p "$dir"
  printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$PY" "${args[@]}" > "$dir/command.txt"
  printf '\n' >> "$dir/command.txt"
  env "PYTHONPATH=$SITE:$CODE:$BASE" \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" "${args[@]}" > "$dir/training.stdout.log" 2>&1
  printf '%s\n' "$?" > "$dir/exit_status.txt"
}

for seed in 42 43 44; do
  run_one static "$seed"
  run_one raw_da "$seed"
  run_one viapt "$seed"
done
[[ "$ACTION" == plan ]] && echo "Plan only: no GPU process was started."

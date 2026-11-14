#!/usr/bin/env bash
set -euo pipefail

# Serial 19-run queue for the 20GB server. Use --dry-run first; only --execute
# launches training. The queue never lowers batch 8 or changes workers.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVK_ROOT=${EVK_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}
EVK_PYTHON=${EVK_PYTHON:-python}
EVK_PROTOCOL_SITE=${EVK_PROTOCOL_SITE:-}
EVK_CSV=${EVK_CSV:?Set EVK_CSV}
EVK_DATA_ROOT=${EVK_DATA_ROOT:?Set EVK_DATA_ROOT}
EVK_DINO=${EVK_DINO:?Set EVK_DINO}
EVK_VITL=${EVK_VITL:?Set EVK_VITL}
EVK_SWIN=${EVK_SWIN:?Set EVK_SWIN}
EVK_OUT_ROOT=${EVK_OUT_ROOT:-$EVK_ROOT/output/20gb_vitl_swin_20261030}
ACTION=${1:---dry-run}

case "$ACTION" in
  --dry-run|--execute) ;;
  *) echo "usage: $0 [--dry-run|--execute]" >&2; exit 2 ;;
esac

mkdir -p "$EVK_OUT_ROOT"
LOCK="$EVK_OUT_ROOT/.campaign.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "BLOCKED_ADMISSION: campaign lock already exists: $LOCK" >&2
  exit 2
fi
cleanup_lock() {
  local owner=""
  if [[ -r "$LOCK/pid" ]]; then
    read -r owner < "$LOCK/pid"
  fi
  if [[ "$owner" == "pid=$$" ]]; then
    rm -f "$LOCK/pid"
    rmdir "$LOCK" 2>/dev/null || true
  fi
}
trap cleanup_lock EXIT
echo "pid=$$" > "$LOCK/pid"

bash "$SCRIPT_DIR/preflight_20gb_vitl_swin_campaign.sh"

BASE=(
  --csv_path "$EVK_CSV"
  --data_root "$EVK_DATA_ROOT"
  --data_pipeline ijepa_r1
  --mode ordinal
  --train_bs 8
  --eval_bs 4
  --num_workers 4
  --epochs 30
  --patience 10
  --min_epochs_before_early_stop 25
  --lr 1e-4
  --max_lr 3e-4
  --pct_start 0.2
  --weight_decay 0
  --grad_clip 1
  --focal_gamma 1.2
  --early_stop_metric accuracy
  --amp
)

PY_PREFIX="$EVK_ROOT/code/baselines:$EVK_ROOT/code"
if [[ -n "$EVK_PROTOCOL_SITE" ]]; then
  PY_PREFIX="$EVK_PROTOCOL_SITE:$PY_PREFIX"
fi

run_one() {
  local family=$1
  local name=$2
  shift 2
  local out="$EVK_OUT_ROOT/$family/$name"
  local done="$out/test_evaluation/test_metrics.json"
  mkdir -p "$out"
  if [[ -f "$done" ]]; then
    echo "SKIP complete: $name"
    return 0
  fi
  local module=$1
  shift
  local command=("$EVK_PYTHON" -m "$module" "${BASE[@]}" --out_dir "$out" "$@")
  {
    echo "RUN $(date -Is) $name"
    printf '%q ' env PYTHONPATH="$PY_PREFIX" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python "${command[@]}"
    echo
  } | tee -a "$EVK_OUT_ROOT/campaign_commands.log"
  if [[ "$ACTION" == "--dry-run" ]]; then
    return 0
  fi
  set +e
  env PYTHONPATH="$PY_PREFIX" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python "${command[@]}" \
    2>&1 | tee "$out/queue.stdout.log"
  local status=${PIPESTATUS[0]}
  set -e
  if [[ $status -ne 0 ]]; then
    if grep -Eiq "out of memory|cuda out|NVML_SUCCESS|CUDACachingAllocator" "$out/queue.stdout.log"; then
      echo "BLOCKED_ADMISSION: trainer failed memory admission; batch remains 8" | tee "$out/BLOCKED_ADMISSION"
    else
      echo "FAILED: trainer exited with status $status" | tee "$out/FAILED"
    fi
    return "$status"
  fi
}

require_vitl_preflight() {
  local manifest="$EVK_OUT_ROOT/vitl_preflight/manifest.json"
  if [[ "$ACTION" == "--execute" ]] && ! grep -Eq '"status"[[:space:]]*:[[:space:]]*"PASS"' "$manifest" 2>/dev/null; then
    echo "BLOCKED_ADMISSION: run the ViT-L BF16 batch-8 preflight first: $manifest" >&2
    exit 2
  fi
}

require_swin_preflight() {
  local manifest="$EVK_OUT_ROOT/swin_preflight/manifest.json"
  if [[ "$ACTION" == "--execute" ]] && ! grep -Eq '"status"[[:space:]]*:[[:space:]]*"PASS"' "$manifest" 2>/dev/null; then
    echo "BLOCKED_ADMISSION: run the complete SuPreM encoder checkpoint preflight first: $manifest" >&2
    exit 2
  fi
}

for seed in 42 43 44 45 46; do
  run_one native_3dino "3dino_no_densebus_davpt_b2_r1_seed${seed}" \
    densetransformer_3dino.train \
    --pretrained_path "$EVK_DINO" --seed "$seed" \
    --adapter_mode v3_legacy_exact --dense_mix none --prompt_mode davpt \
    --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.05 \
    --ml_lambda 0.05 --ml_margin 0.1 --ml_alpha 32 --ml_pool mean --ml_last_n 1 \
    --prompt_head_mode cls --validation_selected_only
done

run_one native_3dino 3dino_densebus_concat_davpt_a1_r1_seed42 \
  densetransformer_3dino.train \
  --pretrained_path "$EVK_DINO" --seed 42 --adapter_mode v3_legacy_exact \
  --dense_mix concat --prompt_mode davpt --num_prompts 5 --guided_prompts 5 \
  --prompt_head_mode cls --validation_selected_only

run_one native_3dino 3dino_densebus_weighted_sum_davpt_a1_r1_seed42 \
  densetransformer_3dino.train \
  --pretrained_path "$EVK_DINO" --seed 42 --adapter_mode v3_legacy_exact \
  --dense_mix weighted_sum --prompt_mode davpt --num_prompts 5 --guided_prompts 5 \
  --prompt_head_mode cls --validation_selected_only

for mix in concat weighted_sum; do
  require_vitl_preflight
  run_one vitl "vitl_densebus_${mix}_r1_seed42" densetransformer.train \
    --pretrained_path "$EVK_VITL" --seed 42 --dim 1024 --depth 24 --heads 16 \
    --mlp_dim 4096 --dim_head 64 --image_size 160 --image_patch_size 16 \
    --frames 120 --frame_patch_size 12 --pool cls --window 24 \
    --dense_mix "$mix" --adapter_mode conv_only --pre_adapter_mode conv_channel \
    --post_adapter_mode conv_spatial --conv_dim 16 --dropout_adapter 0.3 \
    --prompt_mode none --validation_selected_only
  run_one vitl "vitl_densebus_${mix}_davpt_b2_r1_seed42" densetransformer.train \
    --pretrained_path "$EVK_VITL" --seed 42 --dim 1024 --depth 24 --heads 16 \
    --mlp_dim 4096 --dim_head 64 --image_size 160 --image_patch_size 16 \
    --frames 120 --frame_patch_size 12 --pool cls --window 24 \
    --dense_mix "$mix" --adapter_mode conv_only --pre_adapter_mode conv_channel \
    --post_adapter_mode conv_spatial --conv_dim 16 --dropout_adapter 0.3 \
    --prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml \
    --ml_beta 0.05 --ml_lambda 0.05 --ml_margin 0.1 --ml_alpha 32 \
    --ml_pool mean --ml_layers last1 --last_prompt_to_head off \
    --validation_selected_only
  run_one vitl "vitl_densebus_${mix}_dvpt_vanilla_r1_seed42" densetransformer.train \
    --pretrained_path "$EVK_VITL" --seed 42 --dim 1024 --depth 24 --heads 16 \
    --mlp_dim 4096 --dim_head 64 --image_size 160 --image_patch_size 16 \
    --frames 120 --frame_patch_size 12 --pool cls --window 24 \
    --dense_mix "$mix" --adapter_mode conv_only --pre_adapter_mode conv_channel \
    --post_adapter_mode conv_spatial --conv_dim 16 --dropout_adapter 0.3 \
    --prompt_mode dvpt --dvpt_num_prompts 50 --dvpt_latent_dim 20 \
    --validation_selected_only
done

require_swin_preflight
for mix in concat weighted_sum; do
  run_one swin "swin_stage_densebus_${mix}_r1_seed42" denseswin2.stage_train \
    --pretrained_path "$EVK_SWIN" --seed 42 --dense_mix "$mix" \
    --prompt_mode none --validation_selected_only
  run_one swin "swin_stage_densebus_${mix}_davpt_b2_r1_seed42" denseswin2.stage_train \
    --pretrained_path "$EVK_SWIN" --seed 42 --dense_mix "$mix" \
    --prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml \
    --ml_beta 0.05 --ml_lambda 0.05 --ml_margin 0.1 --ml_alpha 32 \
    --validation_selected_only
  run_one swin "swin_stage_densebus_${mix}_dvpt_vanilla_r1_seed42" denseswin2.stage_train \
    --pretrained_path "$EVK_SWIN" --seed 42 --dense_mix "$mix" \
    --prompt_mode dvpt --num_prompts 50 --validation_selected_only
done

echo "PASS_QUEUE_$(echo "$ACTION" | tr -d '-')"

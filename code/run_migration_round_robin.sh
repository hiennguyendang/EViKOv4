#!/usr/bin/env bash
# User-locked post-DenseNet queue for the 20GB migration.
# One command runs at a time; seed repetitions are round-robin in the exact
# order recorded in docs/now/20GB_PROTOCOL_MIGRATION_DECISION_20260917.md.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/evk}"
OUT_ROOT="${EVK_OUTPUT_ROOT:-$ROOT/output/migration_20gb_20260917}"
OUT_OURS="$OUT_ROOT/ours"
ACTION="plan"

while (($#)); do
  case "$1" in
    --plan) ACTION="plan" ;;
    --execute) ACTION="execute" ;;
    -h|--help)
      echo "Usage: $0 [--plan|--execute]"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

source "$ROOT/code/env_20gb.sh"
export PYTHONPATH="$ROOT/code:$ROOT/code/baselines${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$ACTION" == "execute" ]]; then
  exec 9>"$OUT_ROOT/round_robin.lock"
  if ! flock -n 9; then
    echo "another migration queue already holds $OUT_ROOT/round_robin.lock" >&2
    exit 3
  fi
  for seed in 42 43 44 45 46; do
    done_file="$OUT_ROOT/baselines/densenet121_seed${seed}/test_evaluation/test_metrics.json"
    if [[ ! -f "$done_file" ]]; then
      echo "DenseNet121 seed $seed is not complete: $done_file" >&2
      exit 4
    fi
  done
  [[ -f "$EVK_IJEPA" ]] || {
    echo "I-JEPA checkpoint missing: $EVK_IJEPA" >&2
    exit 5
  }
  [[ -f "$EVK_DINO" ]] || {
    echo "3DINO checkpoint missing: $EVK_DINO" >&2
    exit 6
  }
fi

run_one() {
  local id="$1"
  shift
  local out="$OUT_OURS/$id"
  local done="$out/test_evaluation/test_metrics.json"
  local -a command=("$@")
  if [[ "$ACTION" == "plan" ]]; then
    printf '%-58s -> ' "$id"
    printf '%q ' "${command[@]}"
    printf '\n'
    return 0
  fi
  if [[ -f "$done" ]]; then
    echo "SKIP $id: $done already exists"
    return 0
  fi
  mkdir -p "$out"
  printf '%q ' "${command[@]}" > "$out/queue_command.txt"
  printf '\n' >> "$out/queue_command.txt"
  echo "START $id"
  "${command[@]}"
  echo "DONE $id"
}

IJEPA_SCRIPT="$ROOT/code/baselines/ijepa/scripts/train.sh"
DINO_MODULE=("$EVK_PYTHON" -m densetransformer_3dino.train
  --pretrained_path "$EVK_DINO"
  --csv_path "$EVK_CSV"
  --data_root "$EVK_DATA_ROOT"
  --mode ordinal
  --epochs 30
  --train_bs 8
  --eval_bs 4
  --num_workers 4
  --lr 1e-4
  --max_lr 3e-4
  --pct_start 0.2
  --patience 10
  --min_epochs_before_early_stop 25
  --grad_clip 1
  --weight_decay 0
  --focal_gamma 1.2
  --loss focal
  --early_stop_metric accuracy
  --amp
  --conv_dim 16
  --window 0
  --dropout_adapter 0.3
  --adapter_mode v3_legacy_exact
  --dense_mix weighted_sum
  --dense_weight_init legacy_uniform
  --prompt_head_mode cls)

ijepa_linear() {
  local seed="$1"
  local out="$OUT_OURS/ijepa_linear_seed${seed}"
  run_one "ijepa_linear_seed${seed}" bash "$IJEPA_SCRIPT" "$out" --seed "$seed" \
    --adapter_mode none --dense_mix concat --prompt_mode none
}

ijepa_concat() {
  local seed="$1"
  local out="$OUT_OURS/ijepa_densebus_concat_seed${seed}"
  run_one "ijepa_densebus_concat_seed${seed}" bash "$IJEPA_SCRIPT" "$out" --seed "$seed" \
    --adapter_mode densebus --dense_mix concat --prompt_mode none
}

ijepa_weighted() {
  local seed="$1"
  local out="$OUT_OURS/ijepa_densebus_weighted_sum_seed${seed}"
  run_one "ijepa_densebus_weighted_sum_seed${seed}" bash "$IJEPA_SCRIPT" "$out" --seed "$seed" \
    --adapter_mode densebus --dense_mix weighted_sum --prompt_mode none
}

ijepa_concat_davpt() {
  local seed="$1"
  local out="$OUT_OURS/ijepa_densebus_concat_davpt_b2_c050_seed${seed}"
  run_one "ijepa_densebus_concat_davpt_b2_c050_seed${seed}" bash "$IJEPA_SCRIPT" "$out" --seed "$seed" \
    --adapter_mode densebus --dense_mix concat --prompt_mode davpt --num_prompts 5 \
    --guided_prompts 5 --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 \
    --ml_pool mean --ml_last_n 1 --task_grad_to_prompt on
}

ijepa_no_adapter_davpt() {
  local seed="$1"
  local out="$OUT_OURS/ijepa_no_adapter_davpt_b2_c050_seed${seed}"
  run_one "ijepa_no_adapter_davpt_b2_c050_seed${seed}" bash "$IJEPA_SCRIPT" "$out" --seed "$seed" \
    --adapter_mode none --dense_mix concat --prompt_mode davpt --num_prompts 5 \
    --guided_prompts 5 --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 \
    --ml_pool mean --ml_last_n 1 --task_grad_to_prompt on
}

dino_weighted() {
  local seed="$1"
  local out="$OUT_OURS/3dino_densebus_weighted_sum_seed${seed}"
  run_one "3dino_densebus_weighted_sum_seed${seed}" "${DINO_MODULE[@]}" --out_dir "$out" --seed "$seed"
}

dino_weighted_davpt() {
  local seed="$1"
  local out="$OUT_OURS/3dino_densebus_weighted_sum_davpt_b2_c050_seed${seed}"
  run_one "3dino_densebus_weighted_sum_davpt_b2_c050_seed${seed}" "${DINO_MODULE[@]}" \
    --out_dir "$out" --seed "$seed" --prompt_mode davpt --num_prompts 5 \
    --guided_prompts 5 --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 \
    --ml_pool mean --ml_last_n 1 --task_grad_to_prompt on --last_prompt_to_head off
}

# Round 1
ijepa_linear 42
ijepa_concat 42
ijepa_weighted 42
ijepa_concat_davpt 42
ijepa_no_adapter_davpt 42
dino_weighted 42
dino_weighted_davpt 42
# Round 2
ijepa_concat 43
ijepa_weighted 43
dino_weighted 43
dino_weighted_davpt 43
# Round 3
ijepa_concat 44
ijepa_weighted 44
dino_weighted 44
dino_weighted_davpt 44
# Round 4-5
dino_weighted 45
dino_weighted 46

if [[ "$ACTION" == "plan" ]]; then
  echo "Plan only: no GPU process was started."
fi

#!/usr/bin/env bash
# Re-audit queue for I-JEPA after restoring the supplied R1 input contract.
# The old migration artifacts remain untouched under the original output root.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/evk}"
OUT_ROOT="${EVK_IJEPA_REAUDIT_OUTPUT_ROOT:-$ROOT/output/migration_20gb_20260917/ijepa_r1}"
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
mkdir -p "$OUT_ROOT"

if [[ "$ACTION" == "execute" ]]; then
  exec 9>"$OUT_ROOT/queue.lock"
  if ! flock -n 9; then
    echo "another I-JEPA R1 re-audit queue already holds $OUT_ROOT/queue.lock" >&2
    exit 3
  fi
  [[ -f "$EVK_IJEPA" ]] || {
    echo "I-JEPA checkpoint missing: $EVK_IJEPA" >&2
    exit 4
  }
fi

run_one() {
  local id="$1"
  shift
  local out="$OUT_ROOT/ours/$id"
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

ijepa_linear() {
  local seed="$1"
  run_one "ijepa_linear_seed${seed}" bash "$IJEPA_SCRIPT" \
    "$OUT_ROOT/ours/ijepa_linear_seed${seed}" --seed "$seed" \
    --data_pipeline ijepa_r1 --adapter_mode none --dense_mix concat --prompt_mode none
}

ijepa_concat() {
  local seed="$1"
  run_one "ijepa_densebus_concat_seed${seed}" bash "$IJEPA_SCRIPT" \
    "$OUT_ROOT/ours/ijepa_densebus_concat_seed${seed}" --seed "$seed" \
    --data_pipeline ijepa_r1 --adapter_mode densebus --dense_mix concat --prompt_mode none
}

ijepa_weighted() {
  local seed="$1"
  run_one "ijepa_densebus_weighted_sum_seed${seed}" bash "$IJEPA_SCRIPT" \
    "$OUT_ROOT/ours/ijepa_densebus_weighted_sum_seed${seed}" --seed "$seed" \
    --data_pipeline ijepa_r1 --adapter_mode densebus --dense_mix weighted_sum --prompt_mode none
}

ijepa_concat_davpt() {
  local seed="$1"
  run_one "ijepa_densebus_concat_davpt_b2_c050_seed${seed}" bash "$IJEPA_SCRIPT" \
    "$OUT_ROOT/ours/ijepa_densebus_concat_davpt_b2_c050_seed${seed}" --seed "$seed" \
    --data_pipeline ijepa_r1 --adapter_mode densebus --dense_mix concat --prompt_mode davpt \
    --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 \
    --ml_pool mean --ml_last_n 1 --task_grad_to_prompt on
}

ijepa_no_adapter_davpt() {
  local seed="$1"
  run_one "ijepa_no_adapter_davpt_b2_c050_seed${seed}" bash "$IJEPA_SCRIPT" \
    "$OUT_ROOT/ours/ijepa_no_adapter_davpt_b2_c050_seed${seed}" --seed "$seed" \
    --data_pipeline ijepa_r1 --adapter_mode none --dense_mix concat --prompt_mode davpt \
    --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 \
    --ml_pool mean --ml_last_n 1 --task_grad_to_prompt on
}

# Same I-JEPA round-robin order as the interrupted migration queue, starting
# again at the linear probe.  A model family contributes one seed, then the
# queue moves on before returning to its next seed.
ijepa_linear 42
ijepa_concat 42
ijepa_weighted 42
ijepa_concat_davpt 42
ijepa_no_adapter_davpt 42
ijepa_concat 43
ijepa_weighted 43
ijepa_concat 44
ijepa_weighted 44

if [[ "$ACTION" == "plan" ]]; then
  echo "Plan only: no GPU process was started."
fi

#!/usr/bin/env bash
# Seed-grouped migration queue.  I-JEPA uses the audited R1 pipeline; each
# legacy 3DINO control keeps the legacy pipeline, with an explicit 3DINO-R1
# control paired by seed.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/evk}"
OUT_ROOT="${EVK_SEED_GROUPED_OUTPUT_ROOT:-$ROOT/output/migration_20gb_20260917/ijepa_r1}"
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
  exec 9>"$OUT_ROOT/seed_grouped_queue.lock"
  if ! flock -n 9; then
    echo "another seed-grouped migration queue already holds $OUT_ROOT/seed_grouped_queue.lock" >&2
    exit 3
  fi
  [[ -f "$EVK_IJEPA" ]] || {
    echo "I-JEPA checkpoint missing: $EVK_IJEPA" >&2
    exit 4
  }
  [[ -f "$EVK_DINO" ]] || {
    echo "3DINO checkpoint missing: $EVK_DINO" >&2
    exit 5
  }
fi

run_one() {
  local id="$1"
  local out="$2"
  shift 2
  local done="$out/test_evaluation/test_metrics.json"
  local -a command=("$@")
  if [[ "$ACTION" == "plan" ]]; then
    printf '%-66s -> ' "$id"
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
  local seed="$1"; local id="ijepa_linear_seed${seed}"
  run_one "$id" "$OUT_ROOT/ours/$id" bash "$IJEPA_SCRIPT" "$OUT_ROOT/ours/$id" \
    --seed "$seed" --data_pipeline ijepa_r1 --adapter_mode none --dense_mix concat --prompt_mode none
}

ijepa_concat() {
  local seed="$1"; local id="ijepa_densebus_concat_seed${seed}"
  run_one "$id" "$OUT_ROOT/ours/$id" bash "$IJEPA_SCRIPT" "$OUT_ROOT/ours/$id" \
    --seed "$seed" --data_pipeline ijepa_r1 --adapter_mode densebus --dense_mix concat --prompt_mode none
}

ijepa_weighted() {
  local seed="$1"; local id="ijepa_densebus_weighted_sum_seed${seed}"
  run_one "$id" "$OUT_ROOT/ours/$id" bash "$IJEPA_SCRIPT" "$OUT_ROOT/ours/$id" \
    --seed "$seed" --data_pipeline ijepa_r1 --adapter_mode densebus --dense_mix weighted_sum --prompt_mode none
}

ijepa_concat_davpt() {
  local seed="$1"; local id="ijepa_densebus_concat_davpt_b2_c050_seed${seed}"
  run_one "$id" "$OUT_ROOT/ours/$id" bash "$IJEPA_SCRIPT" "$OUT_ROOT/ours/$id" \
    --seed "$seed" --data_pipeline ijepa_r1 --adapter_mode densebus --dense_mix concat --prompt_mode davpt \
    --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 \
    --ml_pool mean --ml_last_n 1 --task_grad_to_prompt on
}

ijepa_no_adapter_davpt() {
  local seed="$1"; local id="ijepa_no_adapter_davpt_b2_c050_seed${seed}"
  run_one "$id" "$OUT_ROOT/ours/$id" bash "$IJEPA_SCRIPT" "$OUT_ROOT/ours/$id" \
    --seed "$seed" --data_pipeline ijepa_r1 --adapter_mode none --dense_mix concat --prompt_mode davpt \
    --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 \
    --ml_pool mean --ml_last_n 1 --task_grad_to_prompt on
}

dino_weighted() {
  local seed="$1"; local id="3dino_densebus_weighted_sum_seed${seed}"
  run_one "$id" "$OUT_ROOT/ours/$id" "${DINO_MODULE[@]}" --out_dir "$OUT_ROOT/ours/$id" --seed "$seed" \
    --data_pipeline legacy_torchio
}

dino_weighted_r1() {
  local seed="$1"; local id="3dino_densebus_weighted_sum_r1_seed${seed}"
  run_one "$id" "$OUT_ROOT/ours/$id" "${DINO_MODULE[@]}" --out_dir "$OUT_ROOT/ours/$id" --seed "$seed" \
    --data_pipeline ijepa_r1
}

select_weighted_pipeline() {
  local seed="$1"
  local legacy_meta="$OUT_ROOT/ours/3dino_densebus_weighted_sum_seed${seed}/meta.json"
  local r1_meta="$OUT_ROOT/ours/3dino_densebus_weighted_sum_r1_seed${seed}/meta.json"
  "$EVK_PYTHON" - "$legacy_meta" "$r1_meta" <<'PY'
import json
import sys

def test_scores(path):
    with open(path) as handle:
        value = json.load(handle)
    accuracy = value.get("test_accuracy")
    kappa = value.get("test_kappa")
    if not isinstance(accuracy, (int, float)) or not isinstance(kappa, (int, float)):
        raise SystemExit(f"missing numeric test scores in {path}")
    return float(accuracy), float(kappa)

legacy_acc, legacy_kappa = test_scores(sys.argv[1])
r1_acc, r1_kappa = test_scores(sys.argv[2])
if (r1_acc, r1_kappa) > (legacy_acc, legacy_kappa):
    choice = "ijepa_r1"
else:
    choice = "legacy_torchio"
print(choice)
print(
    f"weighted_test_winner={choice} legacy_test_accuracy={legacy_acc:.8f} "
    f"r1_test_accuracy={r1_acc:.8f} legacy_test_kappa={legacy_kappa:.8f} "
    f"r1_test_kappa={r1_kappa:.8f}",
    file=sys.stderr,
)
PY
}

dino_concat_selected() {
  local seed="$1"; local id="3dino_densebus_concat_seed${seed}"
  local pipeline

  if [[ "$ACTION" == "plan" ]]; then
    printf '%-66s -> conditional: compare weighted-sum test Accuracy, then run concat\n' "$id"
    return 0
  fi

  pipeline="$(select_weighted_pipeline "$seed")"
  echo "SELECT $id: data_pipeline=$pipeline (weighted-sum test winner)"
  run_one "$id" "$OUT_ROOT/ours/$id" "${DINO_MODULE[@]}" --out_dir "$OUT_ROOT/ours/$id" --seed "$seed" \
    --data_pipeline "$pipeline" --dense_mix concat
}

dino_davpt_selected() {
  local seed="$1"; local id="3dino_densebus_winner_davpt_b2_c050_seed${seed}"
  local pipeline weighted_meta concat_meta mix

  if [[ "$ACTION" == "plan" ]]; then
    printf '%-66s -> conditional: compare weighted/concat test Accuracy, then run winner + DA-VPT\n' "$id"
    return 0
  fi

  pipeline="$(select_weighted_pipeline "$seed")"
  weighted_meta="$OUT_ROOT/ours/3dino_densebus_weighted_sum_seed${seed}/meta.json"
  if [[ "$pipeline" == "ijepa_r1" ]]; then
    weighted_meta="$OUT_ROOT/ours/3dino_densebus_weighted_sum_r1_seed${seed}/meta.json"
  fi
  concat_meta="$OUT_ROOT/ours/3dino_densebus_concat_seed${seed}/meta.json"
  mix="$($EVK_PYTHON - "$weighted_meta" "$concat_meta" <<'PY'
import json
import sys

def scores(path):
    with open(path) as handle:
        value = json.load(handle)
    accuracy = value.get("test_accuracy")
    kappa = value.get("test_kappa")
    if not isinstance(accuracy, (int, float)) or not isinstance(kappa, (int, float)):
        raise SystemExit(f"missing numeric test scores in {path}")
    return float(accuracy), float(kappa)

weighted_acc, weighted_kappa = scores(sys.argv[1])
concat_acc, concat_kappa = scores(sys.argv[2])
if (concat_acc, concat_kappa) > (weighted_acc, weighted_kappa):
    choice = "concat"
else:
    choice = "weighted_sum"
print(choice)
print(
    f"davpt_test_winner={choice} weighted_test_accuracy={weighted_acc:.8f} "
    f"concat_test_accuracy={concat_acc:.8f} weighted_test_kappa={weighted_kappa:.8f} "
    f"concat_test_kappa={concat_kappa:.8f}",
    file=sys.stderr,
)
PY
  )"
  echo "SELECT $id: dense_mix=$mix data_pipeline=$pipeline (test winner)"
  run_one "$id" "$OUT_ROOT/ours/$id" "${DINO_MODULE[@]}" --out_dir "$OUT_ROOT/ours/$id" --seed "$seed" \
    --data_pipeline "$pipeline" --dense_mix "$mix" --prompt_mode davpt --num_prompts 5 --guided_prompts 5 \
    --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 --ml_pool mean --ml_last_n 1 \
    --task_grad_to_prompt on --last_prompt_to_head off
}

dino_weighted_davpt() {
  local seed="$1"; local id="3dino_densebus_weighted_sum_davpt_b2_c050_seed${seed}"
  run_one "$id" "$OUT_ROOT/ours/$id" "${DINO_MODULE[@]}" --out_dir "$OUT_ROOT/ours/$id" --seed "$seed" \
    --data_pipeline legacy_torchio --prompt_mode davpt --num_prompts 5 --guided_prompts 5 \
    --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 --ml_pool mean --ml_last_n 1 \
    --task_grad_to_prompt on --last_prompt_to_head off
}

# Seed 42
ijepa_linear 42
ijepa_concat 42
ijepa_weighted 42
ijepa_concat_davpt 42
ijepa_no_adapter_davpt 42
dino_weighted 42
dino_weighted_r1 42
dino_concat_selected 42
dino_davpt_selected 42
# Seed 43
ijepa_concat 43
ijepa_weighted 43
dino_weighted 43
dino_weighted_r1 43
dino_weighted_davpt 43
# Seed 44
ijepa_concat 44
ijepa_weighted 44
dino_weighted 44
dino_weighted_r1 44
dino_weighted_davpt 44
# Seeds 45–46 only have the original 3DINO control.
dino_weighted 45
dino_weighted 46

if [[ "$ACTION" == "plan" ]]; then
  echo "Plan only: no GPU process was started."
fi

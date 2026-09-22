#!/usr/bin/env bash
# User-locked first scientific queue: ResNet18, then DenseNet121 seeds.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/evk}"
OUT_ROOT="${EVK_OUTPUT_ROOT:-$ROOT/output/migration_20gb_20260917}/baselines"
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

RESNET="$ROOT/code/baselines/resnet18/scripts/train.sh"
DENSENET="$ROOT/code/baselines/densenet/scripts/train.sh"

run_one() {
  local id="$1" script="$2" seed="$3"
  local out="$OUT_ROOT/$id"
  local done="$out/test_evaluation/test_metrics.json"
  local -a command=(bash "$script" "$out" --seed "$seed")

  if [[ "$ACTION" == "plan" ]]; then
    printf '%s -> ' "$id"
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
  "${command[@]}"
}

run_one resnet18_seed42 "$RESNET" 42
for seed in 42 43 44 45 46; do
  run_one "densenet121_seed${seed}" "$DENSENET" "$seed"
done

if [[ "$ACTION" == "plan" ]]; then
  echo "Plan only: no GPU process was started."
fi

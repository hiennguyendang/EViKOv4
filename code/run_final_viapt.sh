#!/usr/bin/env bash
# Execute the declared ViaPT queue one logical slot at a time.
# Default action is --plan; use --execute explicitly for GPU training.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/evk}"
PY="${EVK_PYTHON:-/network-volume/evk/.venv/bin/python}"
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE="${EVK_PROTOCOL_SITE:-}"
CSV="${EVK_CSV:-/network-volume/data/unified_xray_mri_label.csv}"
DATA="${EVK_DATA_ROOT:-/network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy/}"
DINO="${EVK_DINO:-/network-volume/pretrained/3dino_vit_weights.pth}"
OUT_ROOT="${EVK_VIAPT_OUT:-${EVK_OUTPUT_ROOT:-$ROOT/output/migration_20gb_20260917}}"
ACTION="plan"
FILTER="all"

if [[ -n "$SITE" ]]; then
  RUNTIME_PYTHONPATH="$SITE:$CODE:$BASE"
else
  RUNTIME_PYTHONPATH="$CODE:$BASE"
fi

usage() {
  echo "Usage: $0 [--plan|--execute] [--run ID|--wave W0|W1|W2|W3|V]"
}
while (($#)); do
  case "$1" in
    --plan) ACTION="plan" ;;
    --execute) ACTION="execute" ;;
    --run) shift; FILTER="${1:?missing run id}" ;;
    --wave) shift; FILTER="${1:?missing wave}" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done

COMMON=(
  -m eviko_conv.train
  --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA"
  --head softmax --loss focal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 4
  --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1
  --weight_decay 0 --focal_gamma 1.2 --seed 42 --early_stop_metric accuracy --amp
  --dense_mode full --dense_mix weighted_sum --dp 16
  --use_vpt --vpt_len 5 --vpt_ctx densebus --vpt_pool attn
  --vpt_mode context --vpt_base_mode semantic --prompt_head_mode cls
  --no_vpt_share_up --viapt_instance_prompts 3 --viapt_pca_dim 128 --viapt_sample_mode fixed
)

RUNS=(
  W0-S W0-C0-1P W0-C0-2P
  W1-C1 W1-C2 W1-C3
  W2-C4 W2-C5-FULL W2-C6
  W3-F1 W3-F2 W3-F3 W3-MF W3-MD W3-3P W3-3P-off
  V-G1D V-MLP
)

matches() {
  local id="$1"
  [[ "$FILTER" == "all" || "$FILTER" == "$id" ]] && return 0
  case "$FILTER" in
    W0|W1|W2|W3|V) [[ "$id" == "$FILTER"-* ]] ;;
    *) return 1 ;;
  esac
}

record_inputs() {
  mkdir -p "$OUT_ROOT"
  if command -v sha256sum >/dev/null 2>&1 && [[ -f "$CSV" && -f "$DINO" ]]; then
    sha256sum "$CSV" "$DINO" > "$OUT_ROOT/input.sha256"
    if [[ -d "$CODE/eviko_conv" ]]; then
      find "$CODE/eviko_conv" -type f -name '*.py' -print0 |
        sort -z | xargs -0 sha256sum > "$OUT_ROOT/source.sha256"
    fi
  fi
  printf '%s\n' "root=$ROOT" "python=$PY" "csv=$CSV" "data=$DATA" "dino=$DINO" \
    "generated_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "$OUT_ROOT/manifest.env"
}

run_one() {
  local id="$1" mode="" memory="none" schedule="e1" arch="conv3d" update="base"
  local da="off" kl="0" p1="10" p2="20" warmup="10"
  local dir="$OUT_ROOT/$id"
  local -a args=("${COMMON[@]}")

  case "$id" in
    W0-S) mode="static"; schedule="one_phase" ;;
    W0-C0-1P) mode="current"; schedule="one_phase" ;;
    W0-C0-2P) mode="current"; schedule="e1" ;;
    W1-C1) mode="c1"; kl="1e-4" ;;
    W1-C2) mode="c2" ;;
    W1-C3) mode="c3"; kl="1e-4" ;;
    W2-C4) mode="c4" ;;
    W2-C5-FULL) mode="c5"; memory="full_output" ;;
    W2-C6) mode="c6"; kl="1e-4" ;;
    W3-F1) echo "$id is an alias for the selected clean winner; no fresh run"; return 0 ;;
    W3-F2) mode="c5"; memory="full_output"; da="always"; kl="0";
      args+=(--use_ml --ml_proxy base --ml_beta .05 --ml_lambda .05 --ml_layers last1) ;;
    W3-F3) mode="c5"; memory="full_output"; da="warmup"; kl="0";
      args+=(--use_ml --ml_proxy base --ml_beta .05 --ml_lambda .05 --ml_layers last1) ;;
    W3-MF) mode="c5"; memory="full_output" ;;
    W3-MD) mode="c5"; memory="generated_delta" ;;
    W3-3P) mode="c5"; memory="full_output"; schedule="e2"; da="always"; p1="10"; p2="20" ;
      args+=(--use_ml --ml_proxy base --ml_beta .05 --ml_lambda .05 --ml_layers last1 --viapt_da_schedule always) ;;
    W3-3P-off) mode="c5"; memory="full_output"; schedule="e2"; da="warmup"; p1="10"; p2="20" ;
      args+=(--use_ml --ml_proxy base --ml_beta .05 --ml_lambda .05 --ml_layers last1 --viapt_da_schedule warmup) ;;
    V-G1D) mode="c1"; arch="conv1d"; kl="1e-4" ;;
    V-MLP) mode="c1"; arch="mlp"; kl="1e-4" ;;
    *) echo "unknown run id: $id" >&2; return 2 ;;
  esac

  args+=(--out_dir "$dir" --viapt_mode "$mode" --viapt_memory "$memory"
         --viapt_generator_arch "$arch" --viapt_update "$update"
         --viapt_phase_schedule "$schedule" --viapt_phase1_end "$p1"
         --viapt_phase2_end "$p2" --viapt_da_schedule "$da"
         --viapt_da_warmup_end "$warmup" --viapt_kl_beta "$kl")

  if [[ "$ACTION" == "plan" ]]; then
    printf '%s -> ' "$id"
    printf '%q ' env "PYTHONPATH=$RUNTIME_PYTHONPATH" \
      PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$PY" "${args[@]}"
    printf '\n'
    return 0
  fi
  if [[ -f "$dir/test_metrics.json" && "${EVK_REUSE_DONE:-0}" != 1 ]]; then
    echo "SKIP $id: test_metrics.json already exists"
    return 0
  fi
  mkdir -p "$dir"
  printf '%q ' env "PYTHONPATH=$RUNTIME_PYTHONPATH" \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$PY" "${args[@]}" > "$dir/command.txt"
  printf '\n' >> "$dir/command.txt"
  env "PYTHONPATH=$RUNTIME_PYTHONPATH" \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" "${args[@]}" > "$dir/training.stdout.log" 2>&1
  printf '%s\n' "$?" > "$dir/exit_status.txt"
}

record_inputs
for id in "${RUNS[@]}"; do
  matches "$id" || continue
  run_one "$id"
done
if [[ "$ACTION" == "plan" ]]; then
  echo "Plan only: no GPU process was started."
fi

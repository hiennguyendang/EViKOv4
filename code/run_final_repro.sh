#!/usr/bin/env bash
# Reproducibility qualification queue R6-R9.  Default action is --plan.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/hungph-data/evk}"
PY="${EVK_PYTHON:-/network-volume/hungph-data/mri_venv/bin/python}"
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE="${EVK_PROTOCOL_SITE:-/network-volume/hungph-data/evk_runtime/protocol_site}"
STRICT_SITE="${EVK_STRICT_SITE:-$CODE/strict_determinism_site}"
CSV="${EVK_CSV:-/network-volume/hungph-data/data/unified_xray_mri_label.csv}"
DATA="${EVK_DATA_ROOT:-/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/}"
DINO="${EVK_DINO:-/network-volume/hungph-data/pretrained/3dino_vit_weights.pth}"
OUT_ROOT="${EVK_REPRO_OUT:-$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/final_repro_20260904}"
ACTION="plan"
FILTER="all"

usage() { echo "Usage: $0 [--plan|--execute] [--group R6|R7|R8|R9|all]"; }
while (($#)); do
  case "$1" in
    --plan) ACTION="plan" ;;
    --execute) ACTION="execute" ;;
    --group) shift; FILTER="${1:?missing group}" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done

ENV_BASE=(
  "PYTHONPATH=$SITE:$CODE:$BASE"
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
)

b2_args() {
  local out="$1" stop="$2" prepass="$3"
  printf '%s\n' \
    -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" \
    --pretrained_path "$DINO" --mode ordinal --epochs 30 --stop_after_epoch "$stop" \
    --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 \
    --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal \
    --dense_mix weighted_sum --window 0 --conv_dim 16 --dropout_adapter 0.3 --seed 42 \
    --early_stop_metric accuracy --amp --prompt_mode davpt --num_prompts 5 --guided_prompts 5 \
    --task_grad_to_prompt on --last_prompt_to_head off --ml_pool mean --ml_last_n 1 \
    --use_prompt_ml --ml_beta .050 --ml_lambda .050
}

b2_cmd() {
  local out="$1" stop="$2" prepass="$3"
  b2_args "$out" "$stop" "$prepass"
}

h0_cmd() {
  local out="$1" stop="$2"
  printf '%s\n' \
    -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" \
    --pretrained_path "$DINO" --mode ordinal --epochs 30 --stop_after_epoch "$stop" \
    --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 \
    --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal \
    --dense_mix weighted_sum --window 0 --conv_dim 16 --dropout_adapter 0.3 --seed 42 \
    --early_stop_metric accuracy --amp --prompt_mode none --adapter_mode none
}

dn_cmd() {
  local out="$1" stop="$2"
  printf '%s\n' \
    -m densenet.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" \
    --pretrained_path "$DINO" --mode ordinal --epochs 30 --stop_after_epoch "$stop" \
    --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 \
    --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal \
    --seed 42 --early_stop_metric accuracy --amp --depth 121
}

g1_cmd() {
  local out="$1" stop="$2"
  printf '%s\n' \
    -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" --loss focal --epochs 30 \
    --stop_after_epoch "$stop" --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 \
    --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 \
    --focal_gamma 1.2 --seed 42 --early_stop_metric accuracy --amp --dense_mode full \
    --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated \
    --vpt_pool attn --vpt_dualbus_fusion true_mix --vpt_base_mode no_base \
    --vpt_mode context --prompt_head_mode cls --no_vpt_share_up --viapt_mode off
}

matches() {
  local id="$1"
  [[ "$FILTER" == all || "$FILTER" == "$id" ]] && return 0
  [[ "$id" == "$FILTER"-* ]]
}

run_job() {
  local id="$1" strict="$2" prepass="$3"
  shift 3
  local dir="$OUT_ROOT/$id"
  local -a cmd=("$@") envs=("${ENV_BASE[@]}")
  if [[ "$strict" == 1 ]]; then
    envs+=("EVK_STRICT_DETERMINISM=1" "CUBLAS_WORKSPACE_CONFIG=:4096:8" "PYTHONPATH=$STRICT_SITE:$SITE:$CODE:$BASE")
  fi
  if [[ "$prepass" != none ]]; then
    envs+=("DAVPT_SEMANTIC_PREPASS_MODE=$prepass")
  fi
  if [[ "$ACTION" == plan ]]; then
    printf '%s -> ' "$id"
    printf '%q ' env "${envs[@]}" "$PY" "${cmd[@]}"
    printf '\n'
    return 0
  fi
  mkdir -p "$dir"
  printf '%q ' env "${envs[@]}" "$PY" "${cmd[@]}" > "$dir/command.txt"
  printf '\n' >> "$dir/command.txt"
  env "${envs[@]}" "$PY" "${cmd[@]}" > "$dir/training.stdout.log" 2>&1
  printf '%s\n' "$?" > "$dir/exit_status.txt"
}

run_pair() {
  local prefix="$1" strict="$2" prepass="$3" kind="$4" stop="$5"
  local -a cmd
  case "$kind" in
    b2) mapfile -t cmd < <(b2_cmd "$OUT_ROOT/${prefix}_a" "$stop" "$prepass") ;;
    h0) mapfile -t cmd < <(h0_cmd "$OUT_ROOT/${prefix}_a" "$stop") ;;
    dn) mapfile -t cmd < <(dn_cmd "$OUT_ROOT/${prefix}_a" "$stop") ;;
    g1) mapfile -t cmd < <(g1_cmd "$OUT_ROOT/${prefix}_a" "$stop") ;;
    *) echo "unknown kind=$kind" >&2; return 2 ;;
  esac
  # Rebuild each output path so the two replicas cannot share artifacts.
  for suffix in a b; do
    case "$kind" in
      b2) mapfile -t cmd < <(b2_cmd "$OUT_ROOT/${prefix}_${suffix}" "$stop" "$prepass") ;;
      h0) mapfile -t cmd < <(h0_cmd "$OUT_ROOT/${prefix}_${suffix}" "$stop") ;;
      dn) mapfile -t cmd < <(dn_cmd "$OUT_ROOT/${prefix}_${suffix}" "$stop") ;;
      g1) mapfile -t cmd < <(g1_cmd "$OUT_ROOT/${prefix}_${suffix}" "$stop") ;;
    esac
    run_job "${prefix}_${suffix}" "$strict" "$prepass" "${cmd[@]}"
  done
}

record_inputs() {
  mkdir -p "$OUT_ROOT"
  if command -v sha256sum >/dev/null 2>&1 && [[ -f "$CSV" && -f "$DINO" ]]; then
    sha256sum "$CSV" "$DINO" > "$OUT_ROOT/input.sha256"
    if [[ -d "$CODE/eviko_conv" ]]; then
      find "$CODE/eviko_conv" "$CODE/baselines/common" "$CODE/baselines/densetransformer_3dino" \
        -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$OUT_ROOT/source.sha256"
    fi
  fi
}

record_inputs

# R6: two replicas for B2, head-only, DenseNet and the current EViKO G1.
if matches R6-B2; then run_pair R6-B2 0 auto b2 10; fi
if matches R6-H0; then run_pair R6-H0 0 none h0 10; fi
if matches R6-DN; then run_pair R6-DN 0 none dn 10; fi
if matches R6-G1; then run_pair R6-G1 0 none g1 10; fi

# R7: auto is the skip/identity pre-pass for M=C; force runs the explicit pass.
for spec in off_skip:0:auto off_force:0:force strict_skip:1:auto strict_force:1:force; do
  IFS=: read -r cell strict pre <<< "$spec"
  if matches "R7-${cell}"; then run_pair "R7-${cell}" "$strict" "$pre" b2 1; fi
done

# R8: uninterrupted E1-E3, E1 stop + resume to E3, for B2 and G1.
for kind in b2 g1; do
  prefix="R8-${kind}"
  if matches "$prefix"; then
    if [[ "$kind" == b2 ]]; then mapfile -t cmd < <(b2_cmd "$OUT_ROOT/${prefix}_uninterrupted" 3 auto)
    else mapfile -t cmd < <(g1_cmd "$OUT_ROOT/${prefix}_uninterrupted" 3)
    fi
    run_job "${prefix}_uninterrupted" 0 none "${cmd[@]}"
    if [[ "$kind" == b2 ]]; then mapfile -t cmd < <(b2_cmd "$OUT_ROOT/${prefix}_resume" 1 auto)
    else mapfile -t cmd < <(g1_cmd "$OUT_ROOT/${prefix}_resume" 1)
    fi
    run_job "${prefix}_resume_e1" 0 none "${cmd[@]}"
    if [[ "$kind" == b2 ]]; then mapfile -t cmd < <(b2_cmd "$OUT_ROOT/${prefix}_resume" 3 auto)
    else mapfile -t cmd < <(g1_cmd "$OUT_ROOT/${prefix}_resume" 3)
    fi
    cmd+=(--resume)
    run_job "${prefix}_resume_to_e3" 0 none "${cmd[@]}"
  fi
done

# R9: two solo observations and two concurrent observations of the B2 command.
if matches R9; then
  run_pair R9-solo 0 auto b2 3
  if [[ "$ACTION" == plan ]]; then
    echo "R9-dual_a/R9-dual_b -> concurrent B2 E1-E3 pair"
  else
    mapfile -t cmd_a < <(b2_cmd "$OUT_ROOT/R9-dual_a" 3 auto)
    mapfile -t cmd_b < <(b2_cmd "$OUT_ROOT/R9-dual_b" 3 auto)
    run_job R9-dual_a 0 auto "${cmd_a[@]}" & p1=$!
    run_job R9-dual_b 0 auto "${cmd_b[@]}" & p2=$!
    wait "$p1"; wait "$p2"
  fi
fi

[[ "$ACTION" == plan ]] && echo "Plan only: no GPU process was started."

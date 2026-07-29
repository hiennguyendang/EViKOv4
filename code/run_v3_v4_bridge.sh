#!/usr/bin/env bash
# Controlled cumulative bridge: DenseTransformer/v3 -> v4 adapter design.
# Every stage inherits all flags from the previous stage and changes one factor.
# Protocol is fixed by code/PROTOCOL.md: true bs8, BF16, NW8, seed42, 30 epochs.
set -u

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/bridge_v3_to_v4"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA_ROOT="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITB="/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"
RESULT_UPDATER="$CODE/update_hungph_results.py"
MAX_JOBS=2

mkdir -p "$OUT"
cd "$CODE/baselines"

declare -a NAMES=(
  bridge_b1_bus_predrop
  bridge_b2_activation_v4
  bridge_b3_multiscale
  bridge_b4_patchonly
  bridge_b5_single_down
  bridge_b6_weighted_sum
  bridge_b7_dropout01
  bridge_b8_uniform_mean
)

# B0 is the completed DenseTransformer result:
# center-weighted/sum-RGB + all-token concat + two-stage down + single conv
# + legacy activations + post-dropout bus + adapter dropout 0.3.
declare -A FLAGS=(
  [bridge_b1_bus_predrop]='--bus_tap pre_dropout'
  [bridge_b2_activation_v4]='--bus_tap pre_dropout --activation_style v4'
  [bridge_b3_multiscale]='--bus_tap pre_dropout --activation_style v4 --conv_style multiscale'
  [bridge_b4_patchonly]='--bus_tap pre_dropout --activation_style v4 --conv_style multiscale --dense_token_scope patch'
  [bridge_b5_single_down]='--bus_tap pre_dropout --activation_style v4 --conv_style multiscale --dense_token_scope patch --down_style single'
  [bridge_b6_weighted_sum]='--bus_tap pre_dropout --activation_style v4 --conv_style multiscale --dense_token_scope patch --down_style single --dense_mix weighted_sum'
  [bridge_b7_dropout01]='--bus_tap pre_dropout --activation_style v4 --conv_style multiscale --dense_token_scope patch --down_style single --dense_mix weighted_sum --dropout_adapter 0.1'
  [bridge_b8_uniform_mean]='--bus_tap pre_dropout --activation_style v4 --conv_style multiscale --dense_token_scope patch --down_style single --dense_mix weighted_sum --dropout_adapter 0.1 --patch_embed_strategy replicate --patch_rgb_reduce mean'
)

update_results() {
  "$PYTHON" "$RESULT_UPDATER" || \
    echo "[$(date '+%F %T')] WARN live result table update failed"
}

alive() {
  local p="$1" st
  [[ -r "/proc/$p/stat" ]] || return 1
  st=$(awk '{print $3}' "/proc/$p/stat" 2>/dev/null) || return 1
  [[ -n "$st" && "$st" != Z* ]]
}

declare -a ACTIVE=()

prune_active() {
  local new=() p
  for p in "${ACTIVE[@]}"; do
    alive "$p" && new+=("$p")
  done
  ACTIVE=("${new[@]}")
}

wait_slot() {
  while :; do
    prune_active
    (( ${#ACTIVE[@]} < MAX_JOBS )) && return 0
    sleep 60
  done
}

wait_all() {
  while :; do
    prune_active
    (( ${#ACTIVE[@]} == 0 )) && return 0
    sleep 60
  done
}

run_one() {
  local name="$1" out="$OUT/$1" log="$OUT/$1.log"
  mkdir -p "$out"
  if [[ -f "$out/test_evaluation/test_metrics.json" ]]; then
    echo "[$(date '+%F %T')] SKIP $name (test_metrics.json exists)"
    update_results
    return 0
  fi
  if pgrep -f -- "--out_dir $out " >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] KEEP $name (already running)"
    update_results
    return 0
  fi

  echo "[$(date '+%F %T')] START $name flags=${FLAGS[$name]}"
  PYTHONPATH="$SITE:$CODE/baselines" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m densetransformer.train \
    --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" \
    --pretrained_path "$VITB" --mode ordinal \
    --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 \
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
    --seed 42 --early_stop_metric accuracy --amp \
    ${FLAGS[$name]} > "$log" 2>&1 \
  && echo "[$(date '+%F %T')] DONE $name" >> "$log" \
  || echo "[$(date '+%F %T')] FAIL $name (inspect $log)" >> "$log"
  update_results
}

echo "[$(date '+%F %T')] BRIDGE QUEUE START stages=${#NAMES[@]} max_jobs=$MAX_JOBS"
update_results
for name in "${NAMES[@]}"; do
  wait_slot
  run_one "$name" &
  ACTIVE+=("$!")
  sleep 2
  update_results
done
wait_all
echo "[$(date '+%F %T')] BRIDGE QUEUE FINISHED"
update_results

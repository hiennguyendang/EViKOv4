#!/usr/bin/env bash
# Targeted additions on the exact best DenseTransformer/EViKO-v3 configuration.
# Protocol: true batch 8, BF16, NW8, seed 42, 30 epochs.
set -u

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_targeted_ablation"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA_ROOT="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITB="/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"
RESULT_UPDATER="$CODE/update_hungph_results.py"
MAX_JOBS=2

mkdir -p "$OUT"
cd "$CODE/baselines"

declare -a NAMES=(
  v3_control_focal
  v3_ce_control
  v3_focal_ord01
  v3_focal_ord025
  v3_3dino_focal
  v3_3dino_ordinal
)

declare -A FLAGS=(
  [v3_ordinal]='--loss ordinal_ce'
  [v3_davpt]='--prompt_mode davpt --num_prompts 5 --use_prompt_ml'
  [v3_prebus_noshare]='--prompt_mode prebus_noshare --num_prompts 5'
  [v3_ordinal_davpt]='--loss ordinal_ce --prompt_mode davpt --num_prompts 5 --use_prompt_ml'
  [v3_ordinal_prebus_noshare]='--loss ordinal_ce --prompt_mode prebus_noshare --num_prompts 5'
  [v3_prebus_noshare_ml]='--prompt_mode prebus_noshare --num_prompts 5 --use_prompt_ml'
  [v3_ordinal_prebus_noshare_ml]='--loss ordinal_ce --prompt_mode prebus_noshare --num_prompts 5 --use_prompt_ml'
  [v3_control_focal]=''
  [v3_ce_control]='--loss ce'
  [v3_focal_ord01]='--loss focal_ordinal --ordinal_weight 0.1'
  [v3_focal_ord025]='--loss focal_ordinal --ordinal_weight 0.25'
)

update_results() {
  "$PYTHON" "$RESULT_UPDATER" || \
    echo "[$(date '+%F %T')] WARN live result table update failed"
}

alive() {
  local pid="$1" state
  [[ -r "/proc/$pid/stat" ]] || return 1
  state=$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null) || return 1
  [[ -n "$state" && "$state" != Z* ]]
}

declare -a ACTIVE=()

prune_active() {
  local kept=() pid
  for pid in "${ACTIVE[@]}"; do
    alive "$pid" && kept+=("$pid")
  done
  ACTIVE=("${kept[@]}")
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
    echo "[$(date '+%F %T')] SKIP $name (already complete)"
    update_results
    return 0
  fi
  if pgrep -f -- "[d]ensetransformer.train.*--out_dir $out " >/dev/null 2>&1; then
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
    --ml_beta 0.05 --ml_lambda 0.05 --ml_margin 0.1 --ml_alpha 32 \
    --seed 42 --early_stop_metric accuracy --amp --resume \
    ${FLAGS[$name]} > "$log" 2>&1 \
  && echo "[$(date '+%F %T')] DONE $name" >> "$log" \
  || echo "[$(date '+%F %T')] FAIL $name (inspect $log)" >> "$log"
  update_results
}

run_3dino_one() {
  local name="$1" out="$OUT/$1" log="$OUT/$1.log" loss="$2"
  mkdir -p "$out"
  if [[ -f "$out/test_metrics.json" ]]; then
    echo "[$(date '+%F %T')] SKIP $name (already complete)"
    update_results
    return 0
  fi
  if pgrep -f -- "[e]viko_conv.train.*--out_dir $out " >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] KEEP $name (already running)"
    update_results
    return 0
  fi

  echo "[$(date '+%F %T')] START $name flags=3DINO loss=$loss"
  PYTHONPATH="$SITE:$CODE" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m eviko_conv.train \
    --backbone vit_3dino --head softmax --loss "$loss" \
    --pretrained_path "$DINO" \
    --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" --resume \
    --dense_mode full --dense_mix concat --dp 16 --pool cls \
    --epochs 30 --train_bs 8 --grad_accum 1 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --head_dropout 0 \
    --seed 42 --early_stop_metric accuracy --amp > "$log" 2>&1 \
  && echo "[$(date '+%F %T')] DONE $name" >> "$log" \
  || echo "[$(date '+%F %T')] FAIL $name (inspect $log)" >> "$log"
  update_results
}

echo "[$(date '+%F %T')] V3 TARGETED QUEUE START runs=${#NAMES[@]} max_jobs=$MAX_JOBS"
update_results
for name in "${NAMES[@]}"; do
  wait_slot
  case "$name" in
    v3_3dino_focal) run_3dino_one "$name" focal ;;
    v3_3dino_ordinal) run_3dino_one "$name" ordinal_ce ;;
    *) run_one "$name" ;;
  esac &
  ACTIVE+=("$!")
  sleep 2
  update_results
done
wait_all
echo "[$(date '+%F %T')] V3 TARGETED QUEUE FINISHED"
update_results

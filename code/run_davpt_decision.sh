#!/usr/bin/env bash
# Eight-run DA-VPT decision matrix.
#
# This script is intentionally backbone-conditional: choose DAVPT_BACKBONE only
# after v3_3dino_focal and v3_3dino_ordinal have both been evaluated.  The
# matrix keeps five total prompts/layer and varies only the number of semantic
# guided prompts (M=5 vs M=3), ML term, patch pooling, and guided depth.
set -u

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA_ROOT="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITB="/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"
RUN_ROOT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42"
RESULT_UPDATER="$CODE/update_hungph_results.py"
MAX_JOBS="${MAX_JOBS:-2}"

: "${DAVPT_BACKBONE:?Set DAVPT_BACKBONE=densetransformer or 3dino after the controls finish}"
: "${DAVPT_LOSS:?Set DAVPT_LOSS=focal or ordinal_ce after choosing the base loss}"

case "$DAVPT_BACKBONE" in
  densetransformer|3dino) ;;
  *) echo "DAVPT_BACKBONE must be densetransformer or 3dino" >&2; exit 2 ;;
esac
case "$DAVPT_LOSS" in
  focal|ordinal_ce) ;;
  *) echo "DAVPT_LOSS must be focal or ordinal_ce" >&2; exit 2 ;;
esac

OUT="$RUN_ROOT/davpt_decision/${DAVPT_BACKBONE}_${DAVPT_LOSS}"
mkdir -p "$OUT"
cd "$CODE"

# Do not accidentally start DA-VPT before the unresolved 3DINO control pair.
if [[ "${WAIT_FOR_3DINO_CONTROLS:-1}" == 1 ]]; then
  CTRL="$RUN_ROOT/v3_targeted_ablation"
  for f in "$CTRL/v3_3dino_focal/test_metrics.json" \
           "$CTRL/v3_3dino_ordinal/test_metrics.json"; do
    if [[ ! -f "$f" ]]; then
      echo "Controls incomplete; waiting before DA-VPT: $f" >&2
      exit 3
    fi
  done
fi

# Priority order: prompt-only and canonical both-term first; then term
# decomposition, pooling, and the 2x2 (guided depth x M) factorial.
RUNS=(
  raw_vpt
  davpt_both_m5_l1
  davpt_patch_only
  davpt_cls_only
  davpt_tokens_m5_l1
  davpt_both_m5_lq
  davpt_both_m3_l1
  davpt_both_m3_lq
)

declare -A FLAGS
if [[ "$DAVPT_BACKBONE" == densetransformer ]]; then
  FLAGS[raw_vpt]='--prompt_mode davpt --num_prompts 5 --guided_prompts 5'
  FLAGS[davpt_both_m5_l1]='--prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool mean --ml_layers last1'
  FLAGS[davpt_patch_only]='--prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.02 --ml_lambda 0 --ml_pool mean --ml_layers last1'
  FLAGS[davpt_cls_only]='--prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0 --ml_lambda 0.02 --ml_pool mean --ml_layers last1'
  FLAGS[davpt_tokens_m5_l1]='--prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool tokens --ml_layers last1'
  FLAGS[davpt_both_m5_lq]='--prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool mean --ml_layers deep_quarter'
  FLAGS[davpt_both_m3_l1]='--prompt_mode davpt --num_prompts 5 --guided_prompts 3 --use_prompt_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool mean --ml_layers last1'
  FLAGS[davpt_both_m3_lq]='--prompt_mode davpt --num_prompts 5 --guided_prompts 3 --use_prompt_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool mean --ml_layers deep_quarter'
else
  FLAGS[raw_vpt]='--use_vpt --vpt_mode raw --vpt_len 5 --guided_prompts 5'
  FLAGS[davpt_both_m5_l1]='--use_vpt --vpt_mode raw --vpt_len 5 --guided_prompts 5 --use_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool mean --ml_layers last1'
  FLAGS[davpt_patch_only]='--use_vpt --vpt_mode raw --vpt_len 5 --guided_prompts 5 --use_ml --ml_beta 0.02 --ml_lambda 0 --ml_pool mean --ml_layers last1'
  FLAGS[davpt_cls_only]='--use_vpt --vpt_mode raw --vpt_len 5 --guided_prompts 5 --use_ml --ml_beta 0 --ml_lambda 0.02 --ml_pool mean --ml_layers last1'
  FLAGS[davpt_tokens_m5_l1]='--use_vpt --vpt_mode raw --vpt_len 5 --guided_prompts 5 --use_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool tokens --ml_layers last1'
  FLAGS[davpt_both_m5_lq]='--use_vpt --vpt_mode raw --vpt_len 5 --guided_prompts 5 --use_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool mean --ml_layers deep_quarter'
  FLAGS[davpt_both_m3_l1]='--use_vpt --vpt_mode raw --vpt_len 5 --guided_prompts 3 --use_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool mean --ml_layers last1'
  FLAGS[davpt_both_m3_lq]='--use_vpt --vpt_mode raw --vpt_len 5 --guided_prompts 3 --use_ml --ml_beta 0.02 --ml_lambda 0.02 --ml_pool mean --ml_layers deep_quarter'
fi

update_results() { "$PYTHON" "$RESULT_UPDATER" >/dev/null 2>&1 || true; }
alive() {
  [[ -r "/proc/$1/stat" ]] || return 1
  local state
  state=$(awk '{print $3}' "/proc/$1/stat" 2>/dev/null) || return 1
  [[ "$state" != Z* ]]
}
ACTIVE=()
prune_active() {
  local kept=() pid
  for pid in "${ACTIVE[@]}"; do alive "$pid" && kept+=("$pid"); done
  ACTIVE=("${kept[@]}")
}
wait_slot() {
  while :; do
    prune_active
    (( ${#ACTIVE[@]} < MAX_JOBS )) && return 0
    sleep 30
  done
}
wait_all() {
  while :; do
    prune_active
    (( ${#ACTIVE[@]} == 0 )) && return 0
    sleep 30
  done
}

run_one() {
  local name="$1" out="$OUT/$1" log="$OUT/$1.log" rc
  mkdir -p "$out"
  if [[ -f "$out/test_evaluation/test_metrics.json" || -f "$out/test_metrics.json" ]]; then
    echo "[$(date '+%F %T')] SKIP $name (complete)"; return 0
  fi
  if [[ "$DAVPT_BACKBONE" == densetransformer ]]; then
    pgrep -f -- "[d]ensetransformer.train.*--out_dir $out " >/dev/null 2>&1 && {
      echo "[$(date '+%F %T')] KEEP $name (already running)"; return 0;
    }
  else
    pgrep -f -- "[e]viko_conv.train.*--out_dir $out " >/dev/null 2>&1 && {
      echo "[$(date '+%F %T')] KEEP $name (already running)"; return 0;
    }
  fi
  echo "[$(date '+%F %T')] START $name flags=${FLAGS[$name]}"
  if [[ "$DAVPT_BACKBONE" == densetransformer ]]; then
    PYTHONPATH="$SITE:$CODE/baselines" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$PYTHON" -m densetransformer.train \
      --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" \
      --pretrained_path "$VITB" --mode ordinal --loss "$DAVPT_LOSS" \
      --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 \
      --pct_start 0.2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
      --ml_margin 0.1 --ml_alpha 32 --seed 42 --early_stop_metric accuracy --amp --resume \
      ${FLAGS[$name]} >"$log" 2>&1
    rc=$?
  else
    PYTHONPATH="$SITE:$CODE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$PYTHON" -m eviko_conv.train \
      --backbone vit_3dino --head softmax --loss "$DAVPT_LOSS" --pretrained_path "$DINO" \
      --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" --resume \
      --dense_mode full --dense_mix concat --dp 16 --pool cls --epochs 30 --train_bs 8 \
      --grad_accum 1 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 \
      --head_dropout 0 --seed 42 --early_stop_metric accuracy --amp ${FLAGS[$name]} \
      >"$log" 2>&1
    rc=$?
  fi
  if (( rc == 0 )); then
    echo "[$(date '+%F %T')] DONE $name" >>"$log"
  else
    echo "[$(date '+%F %T')] FAIL $name rc=$rc" >>"$log"
  fi
  update_results
  return "$rc"
}

echo "[$(date '+%F %T')] DA-VPT decision queue base=$DAVPT_BACKBONE loss=$DAVPT_LOSS max_jobs=$MAX_JOBS"
update_results
for name in "${RUNS[@]}"; do
  wait_slot
  run_one "$name" &
  ACTIVE+=("$!")
  sleep 2
done
wait_all
update_results
echo "[$(date '+%F %T')] DA-VPT decision queue finished"

#!/usr/bin/env bash
# Hungph-only queue: protocol BF16/bs8/NW8/seed42, max two 3DINO jobs.
# Usage:
#   setsid bash code/run_hungph_parallel.sh 13567 13568 \
#     > output/server_compare/hungph/parallel.master.log 2>&1 < /dev/null &
#
# The positional arguments are optional PIDs to wait for before starting the queue.
# They are used so this queue never competes with the currently running comparison.
set -u

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/parallel_v4"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA_ROOT="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"
VITB="/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"
BASE_OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/baselines"
VITB_OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/imagenet_v4"
MAX_JOBS=2
EPOCHS=30
BS=8
NW=8
SEED=42
RESULT_UPDATER="$CODE/update_hungph_results.py"

mkdir -p "$OUT"
cd "$CODE"

alive() {
  local p="$1" st
  [[ -r "/proc/$p/stat" ]] || return 1
  st=$(awk '{print $3}' "/proc/$p/stat" 2>/dev/null) || return 1
  [[ -n "$st" && "$st" != Z* ]]
}

update_results() {
  "$PYTHON" "$RESULT_UPDATER" || \
    echo "[$(date '+%F %T')] WARN live result table update failed"
}

declare -a ACTIVE=()
for p in "$@"; do
  [[ "$p" =~ ^[0-9]+$ ]] || continue
  ACTIVE+=("$p")
done

# Do not wait for both current runs: as soon as one slot frees, start the next
# queued run while the other current run continues.
while (( ${#ACTIVE[@]} >= MAX_JOBS )); do
  new=()
  for p in "${ACTIVE[@]}"; do
    if alive "$p"; then
      new+=("$p")
    else
      echo "[$(date '+%F %T')] current/active PID=$p finished; freeing slot"
    fi
  done
  ACTIVE=("${new[@]}")
  (( ${#ACTIVE[@]} >= MAX_JOBS )) && {
    echo "[$(date '+%F %T')] WAIT for one active slot (active=${#ACTIVE[@]}/$MAX_JOBS)"
    sleep 60
  }
done
echo "[$(date '+%F %T')] QUEUE admits new work (active=${#ACTIVE[@]}/$MAX_JOBS)"

# Paused on 2026-07-24: the two GPU slots are reassigned to the controlled
# v3->v4 bridge in run_v3_v4_bridge.sh.  Keep the old order for audit/resume,
# but do not admit any of these jobs from this scheduler.
declare -a NAMES=()
declare -a PAUSED_V4=(
  s2_dense_3dino_s42 s3b_ordinal s3_mode_adjacent
  v4x_prebus_shared v4x_prebus_noshare
  v4x_postbus_noshare v4x_postbus_shared
  v4x_dualbus_gated_noshare v4x_dualbus_gated_shared v4x_dualbus_gated_shared_baseml
  v4x_vpt_raw v4x_vpt_raw_only v4x_vpt_raw_only_ml v4x_prebus_shared_ordinal
  v4x_vpt_static s4_wd05 s4_wd05_drop1
  v4x_lora_qv_r4 v4x_lora_only v4x_vpt_local v4x_vpt_both
  s5_corn_3dino v4x_arc s3b_combo
)
declare -a DEFERRED_V4=(
  v4x_triplane_ord v4x_freqgate_ord s4_drop3 v4x_lora_qv_r8 v4x_lora_qkv_r4
  v4x_arc_scale v4x_arc_dp32 v4x_triplane v4x_freqgate
  v4x_fewshot_full_k1 v4x_fewshot_full_k5 v4x_fewshot_full_k10
  v4x_fewshot_lp_k1 v4x_fewshot_lp_k5 v4x_fewshot_lp_k10
  s3b_scale_learn s3b_inln s3_mix_concat s3_dp24 s3_dp32 s3_Winit_adj
  s3b_multikernel s3b_factorized s3b_deep_half
  v4x_vpt_mean v4x_vpt_M2 v4x_vpt_M10
  v4x_combo_vpt_lora v4x_combo_vpt_triplane v4x_combo_all
  s2_dense_3dino_s43 s2_dense_3dino_s44
  v4x_vpt_densebus_s43 v4x_vpt_densebus_s44
)

declare -A FLAGS=(
  [s2_dense_3dino_s42]='--seed 42'
  [s3b_ordinal]='--loss ordinal_ce'
  [v4x_prebus_shared]='--use_vpt --vpt_ctx prebus'
  [v4x_prebus_noshare]='--use_vpt --vpt_ctx prebus --no_vpt_share_up'
  [v4x_postbus_noshare]='--use_vpt --vpt_ctx postbus --no_vpt_share_up'
  [v4x_postbus_shared]='--use_vpt --vpt_ctx postbus'
  [v4x_dualbus_gated_noshare]='--use_vpt --vpt_ctx dualbus_gated --no_vpt_share_up'
  [v4x_dualbus_gated_shared]='--use_vpt --vpt_ctx dualbus_gated'
  [v4x_dualbus_gated_shared_baseml]='--use_vpt --vpt_ctx dualbus_gated --use_ml --ml_proxy base --ml_beta 0.05 --ml_lambda 0.05'
  [v4x_vpt_raw]='--use_vpt --vpt_mode raw'
  [v4x_vpt_raw_only]='--no_adapter --use_vpt --vpt_mode raw'
  [v4x_vpt_raw_only_ml]='--no_adapter --use_vpt --vpt_mode raw --use_ml --ml_beta 0.05 --ml_lambda 0.05'
  [v4x_prebus_shared_ordinal]='--use_vpt --vpt_ctx prebus --loss ordinal_ce'
  [v4x_vpt_static]='--use_vpt --vpt_ctx local --vpt_static'
  [s4_wd05]='--weight_decay 0.05'
  [s4_wd05_drop1]='--weight_decay 0.05 --head_dropout 0.1'
  [s3_mode_adjacent]='--dense_mode adjacent'
  [v4x_lora_qv_r4]='--use_lora --lora_rank 4'
  [v4x_lora_only]='--no_adapter --use_lora --lora_rank 8'
  [v4x_vpt_local]='--use_vpt --vpt_ctx local'
  [v4x_vpt_both]='--use_vpt --vpt_ctx both'
  [s5_corn_3dino]='--head corn --loss corn'
  [v4x_arc]='--adapter_variant arc'
  [s3b_combo]='--adapter_scale_learn --adapter_in_ln --loss ordinal_ce'
  [v4x_triplane_ord]='--conv_extra triplane --loss ordinal_ce'
  [v4x_freqgate_ord]='--conv_extra freqgate --loss ordinal_ce'
  [s4_drop3]='--head_dropout 0.3'
  [v4x_lora_qv_r8]='--use_lora --lora_rank 8'
  [v4x_lora_qkv_r4]='--use_lora --lora_targets q,k,v'
  [v4x_arc_scale]='--adapter_variant arc --adapter_scale_learn'
  [v4x_arc_dp32]='--adapter_variant arc --dp 32'
  [v4x_triplane]='--conv_extra triplane'
  [v4x_freqgate]='--conv_extra freqgate'
  [v4x_fewshot_full_k1]='--kshot 1'
  [v4x_fewshot_full_k5]='--kshot 5'
  [v4x_fewshot_full_k10]='--kshot 10'
  [v4x_fewshot_lp_k1]='--no_adapter --kshot 1'
  [v4x_fewshot_lp_k5]='--no_adapter --kshot 5'
  [v4x_fewshot_lp_k10]='--no_adapter --kshot 10'
  [s3b_scale_learn]='--adapter_scale_learn'
  [s3b_inln]='--adapter_in_ln'
  [s3_mix_concat]='--dense_mix concat'
  [s3_dp24]='--dp 24'
  [s3_dp32]='--dp 32'
  [s3_Winit_adj]='--dense_W_init favor_adjacent'
  [s3b_multikernel]='--conv_mode multikernel'
  [s3b_factorized]='--conv_factorized'
  [s3b_deep_half]='--adapter_layers deep_half'
  [v4x_vpt_mean]='--use_vpt --vpt_ctx densebus --vpt_pool mean'
  [v4x_vpt_M2]='--use_vpt --vpt_ctx densebus --vpt_len 2'
  [v4x_vpt_M10]='--use_vpt --vpt_ctx densebus --vpt_len 10'
  [v4x_combo_vpt_lora]='--use_vpt --vpt_ctx densebus --use_lora'
  [v4x_combo_vpt_triplane]='--use_vpt --vpt_ctx densebus --conv_extra triplane'
  [v4x_combo_all]='--use_vpt --vpt_ctx densebus --use_lora --conv_extra triplane --loss ordinal_ce'
  [s2_dense_3dino_s43]='--seed 43'
  [s2_dense_3dino_s44]='--seed 44'
  [v4x_vpt_densebus_s43]='--use_vpt --vpt_ctx densebus --seed 43'
  [v4x_vpt_densebus_s44]='--use_vpt --vpt_ctx densebus --seed 44'
)

run_one() {
  local name="$1" out="$OUT/$1" log="$OUT/$1.log"
  mkdir -p "$out"
  if [[ -f "$out/test_metrics.json" ]]; then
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
  PYTHONPATH="$SITE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m eviko_conv.train \
    --backbone vit_3dino --pretrained_path "$DINO" \
    --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" --resume \
    --epochs "$EPOCHS" --train_bs "$BS" --grad_accum 1 --num_workers "$NW" \
    --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --head_dropout 0 \
    --seed "$SEED" --early_stop_metric accuracy --amp \
    ${FLAGS[$name]} > "$log" 2>&1 \
  && PYTHONPATH="$SITE" "$PYTHON" -m eviko_conv.viz \
       --out_dir "$out" --csv_path "$CSV" --data_root "$DATA_ROOT" >> "$log" 2>&1 \
  && echo "[$(date '+%F %T')] DONE $name" >> "$log" \
  || echo "[$(date '+%F %T')] FAIL $name (inspect $log)" >> "$log"
  update_results
}

run_vitb_full() {
  local name="$1" mix="$2" out="$VITB_OUT/$1" log="$VITB_OUT/$1.log"
  mkdir -p "$out"
  if [[ -f "$out/test_metrics.json" ]]; then
    echo "[$(date '+%F %T')] SKIP ImageNet-v4 $name (test_metrics.json exists)"
    update_results
    return 0
  fi
  echo "[$(date '+%F %T')] START ImageNet-v4 $name dense_mode=full dense_mix=$mix"
  PYTHONPATH="$SITE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m eviko_conv.train \
    --backbone vit_base --pretrained_path "$VITB" \
    --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" --resume \
    --epochs "$EPOCHS" --train_bs "$BS" --grad_accum 1 --num_workers "$NW" \
    --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --head_dropout 0 \
    --seed "$SEED" --early_stop_metric kappa --amp \
    --dense_mode full --dense_mix "$mix" --dp 16 > "$log" 2>&1 \
  && PYTHONPATH="$SITE" "$PYTHON" -m eviko_conv.viz \
       --out_dir "$out" --csv_path "$CSV" --data_root "$DATA_ROOT" >> "$log" 2>&1 \
  && echo "[$(date '+%F %T')] DONE ImageNet-v4 $name" >> "$log" \
  || echo "[$(date '+%F %T')] FAIL ImageNet-v4 $name (inspect $log)" >> "$log"
  update_results
}

repair_raw_ml_viz() {
  # Older raw-VPT artifacts were visualized by a rebuild path that omitted
  # vpt_mode and could overwrite test_metrics.json with a context-VPT model.
  # Re-evaluate once with the corrected rebuild before trusting the live table.
  local out="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/eviko_v4/v4x_vpt_raw_ml"
  local log="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/eviko_v4/v4x_vpt_raw_ml.log"
  local marker="$out/.viz_vpt_mode_fixed"
  if [[ -f "$marker" || ! -f "$out/best_acc.pt" ]]; then
    return 0
  fi
  echo "[$(date '+%F %T')] REPAIR raw+ML metrics with vpt_mode-aware viz" >> "$log"
  PYTHONPATH="$SITE" "$PYTHON" -m eviko_conv.viz \
    --out_dir "$out" --csv_path "$CSV" --data_root "$DATA_ROOT" >> "$log" 2>&1 \
  && touch "$marker" \
  && echo "[$(date '+%F %T')] DONE raw+ML metric repair" >> "$log" \
  || echo "[$(date '+%F %T')] FAIL raw+ML metric repair" >> "$log"
  update_results
}

run_baseline() {
  local name="$1" out="$BASE_OUT/$1" log="$BASE_OUT/$1.log"
  mkdir -p "$out"
  if [[ -f "$out/test_evaluation/test_metrics.json" ]]; then
    echo "[$(date '+%F %T')] SKIP baseline $name (test_metrics.json exists)"
    update_results
    return 0
  fi
  if [[ -f "$log" ]] && grep -q "FAIL baseline $name" "$log"; then
    echo "[$(date '+%F %T')] SKIP baseline $name (previous failure recorded)"
    update_results
    return 0
  fi
  # DenseNet is already running as the first baseline; do not duplicate it.
  if pgrep -f -- "--out_dir $out " >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] KEEP baseline $name (already running)"
    update_results
    return 0
  fi
  echo "[$(date '+%F %T')] START baseline $name"
  local extra=(--pretrained_path "$VITB")
  [[ "$name" == swin ]] && extra=(--pretrained_path "$VITB" --swin_pretrained none)
  [[ "$name" == denseswin2 ]] && extra=(--pretrained_path "$VITB" --pretrain_path none)
  ( cd "$CODE/baselines" && \
    PYTHONPATH="$SITE:$CODE/baselines" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PYTHON" -m "$name.train" \
      --csv_path "$CSV" --data_root "$DATA_ROOT" --out_dir "$out" \
      --mode ordinal --epochs "$EPOCHS" --train_bs "$BS" --eval_bs 4 \
      --num_workers "$NW" --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 \
      --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
      --seed "$SEED" --early_stop_metric accuracy --amp "${extra[@]}" \
  ) > "$log" 2>&1 \
    && echo "[$(date '+%F %T')] DONE baseline $name" >> "$log" \
    || echo "[$(date '+%F %T')] FAIL baseline $name (inspect $log)" >> "$log"
  update_results
}

prune_active() {
  local new=() p
  for p in "${ACTIVE[@]}"; do alive "$p" && new+=("$p"); done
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

declare -a BASELINES=(
  resnet18 mobilenetv2 densetransformer convpass eviko_v3 ssf lora efficientnet
)
declare -a DEFERRED_BASELINES=(dvpt evp adaptformer vpt denseswin2)
echo "[$(date '+%F %T')] QUEUE START baselines-first max_jobs=$MAX_JOBS"
echo "[$(date '+%F %T')] PRIORITY v4 count=${#NAMES[@]} | DEFERRED v4 count=${#DEFERRED_V4[@]}"
echo "[$(date '+%F %T')] DEFERRED BASELINES: ${DEFERRED_BASELINES[*]}"

# On scheduler resume, do not let an inherited V4 wrapper get trapped behind a
# baseline barrier when every priority baseline already has a terminal artifact.
baselines_complete=1
for name in "${BASELINES[@]}"; do
  out="$BASE_OUT/$name"
  log="$BASE_OUT/$name.log"
  if [[ -f "$out/test_evaluation/test_metrics.json" ]] || \
     { [[ -f "$log" ]] && grep -q "FAIL baseline $name" "$log"; }; then
    continue
  fi
  baselines_complete=0
  break
done
if (( baselines_complete )); then
  echo "[$(date '+%F %T')] BASELINES ALREADY COMPLETE; bypassing resume barrier"
else
  for name in "${BASELINES[@]}"; do
    # Terminal/already-running entries are bookkeeping, not GPU jobs.
    if [[ -f "$BASE_OUT/$name/test_evaluation/test_metrics.json" ]] || \
       pgrep -f -- "--out_dir $BASE_OUT/$name " >/dev/null 2>&1; then
      run_baseline "$name"
      continue
    fi
    wait_slot
    run_baseline "$name" &
    ACTIVE+=("$!")
  done
  # No queued v4 run starts until every newly launched baseline is complete.
  wait_all
fi

echo "[$(date '+%F %T')] BASELINES COMPLETE; checking two ImageNet-v4 controls"
if [[ -f "$VITB_OUT/v4_vitb_full_weighted_sum/test_metrics.json" && \
      -f "$VITB_OUT/v4_vitb_full_concat/test_metrics.json" ]]; then
  echo "[$(date '+%F %T')] IMAGENET-V4 CONTROLS ALREADY COMPLETE; bypassing resume barrier"
else
  wait_slot
  run_vitb_full v4_vitb_full_weighted_sum weighted_sum &
  ACTIVE+=("$!")
  wait_slot
  run_vitb_full v4_vitb_full_concat concat &
  ACTIVE+=("$!")
  wait_all
fi

echo "[$(date '+%F %T')] IMAGENET-V4 CONTROLS COMPLETE; starting 3DINO-v4 queue"
# Repair the one artifact produced before viz.py rebuilt raw VPT correctly.
# It occupies a normal scheduler slot and never competes with two active jobs.
wait_slot
repair_raw_ml_viz &
ACTIVE+=("$!")
for name in "${NAMES[@]}"; do
  # Completed or currently running entries should not briefly consume ACTIVE
  # and force the next real job to wait for the 60-second polling interval.
  if [[ -f "$OUT/$name/test_metrics.json" ]] || \
     pgrep -f -- "--out_dir $OUT/$name " >/dev/null 2>&1; then
    run_one "$name"
    continue
  fi
  wait_slot
  run_one "$name" &
  ACTIVE+=("$!")
done
wait_all
echo "[$(date '+%F %T')] QUEUE FINISHED"

#!/usr/bin/env bash
# Factorial E1 audit for the historical B2 gap.  Runs serially on one GPU and
# never resumes the Phase-2 queue.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
PY="/network-volume/hungph-data/mri_venv/bin/python"
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
STRICT_SITE="$CODE/strict_determinism_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"
OLD="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24/runs/B2_c050/training_log.txt"
STRICT_SKIP="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/strict_replay_audit_20260817/strict_a_e1/training.stdout.log"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/b2_historical_gap_audit_20260817"
mkdir -p "$OUT"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { printf '[%s] %s\n' "$(now)" "$*" | tee -a "$OUT/audit.log"; }
metric() { tr '\r' '\n' < "$1" | rg '^\[E1\] train [0-9]' | head -n 1; }
train_cmd() {
  "$PY" -m densetransformer_3dino.train \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$1" --pretrained_path "$DINO" \
    --mode ordinal --epochs 30 --stop_after_epoch 1 --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 \
    --focal_gamma 1.2 --loss focal --dense_mix weighted_sum --window 0 --conv_dim 16 \
    --dropout_adapter 0.3 --seed 42 --early_stop_metric accuracy --amp --prompt_mode davpt \
    --num_prompts 5 --guided_prompts 5 --task_grad_to_prompt on --last_prompt_to_head off \
    --ml_pool mean --ml_last_n 1 --use_prompt_ml --ml_beta .050 --ml_lambda .050
}
run_one() {
  local name="$1" strict="$2" prepass="$3" dir="$OUT/$1"
  mkdir -p "$dir"
  log "START $name strict=$strict prepass=$prepass"
  if [[ "$strict" == 1 ]]; then
    CUBLAS_WORKSPACE_CONFIG=:4096:8 EVK_STRICT_DETERMINISM=1 \
      DAVPT_SEMANTIC_PREPASS_MODE="$prepass" \
      PYTHONPATH="$STRICT_SITE:$SITE:$CODE:$BASE" \
      PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
      train_cmd "$dir" > "$dir/training.stdout.log" 2>&1
  else
    DAVPT_SEMANTIC_PREPASS_MODE="$prepass" \
      PYTHONPATH="$SITE:$CODE:$BASE" \
      PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
      train_cmd "$dir" > "$dir/training.stdout.log" 2>&1
  fi
  local line
  line=$(metric "$dir/training.stdout.log")
  [[ -n "$line" ]] || { log "BLOCKED $name: no canonical E1 metric"; return 1; }
  printf '%s=%s\n' "$name" "$line" | tee -a "$OUT/metrics.txt"
  log "DONE $name"
}

find "$BASE/common" "$BASE/densetransformer_3dino" "$STRICT_SITE" -type f -name '*.py' -print0 |
  sort -z | xargs -0 sha256sum > "$OUT/source_files.sha256"
sha256sum "$CSV" "$DINO" > "$OUT/input.sha256"
printf 'old_b2=%s\n' "$(metric "$OLD")" | tee "$OUT/metrics.txt"
printf 'strict_skip_reference=%s\n' "$(metric "$STRICT_SKIP")" | tee -a "$OUT/metrics.txt"

run_one n1_correct_overlay_nonstrict_skip_e1 0 auto
run_one n2_correct_overlay_nonstrict_skip_e1 0 auto
run_one s1_correct_overlay_strict_force_prepass_e1 1 force
run_one n3_correct_overlay_nonstrict_force_prepass_e1 0 force
printf 'DONE %s\n' "$(now)" > "$OUT/complete"

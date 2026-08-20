#!/usr/bin/env bash
# Controlled reproducibility audit.  This is intentionally not a leaderboard run.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
PY="/network-volume/hungph-data/mri_venv/bin/python"
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="$ROOT/../data/unified_xray_mri_label.csv"
DATA="$ROOT/../data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="$ROOT/../pretrained/3dino_vit_weights.pth"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/repro_audit_20260817"
REF="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/repro_current_env_e10/b2_davpt_e10/training.stdout.log"
mkdir -p "$OUT"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { printf '[%s] %s\n' "$(now)" "$*" | tee -a "$OUT/audit.log"; }
record_source() {
  find "$BASE/common" "$BASE/densetransformer_3dino" -type f -name '*.py' -print0 |
    sort -z | xargs -0 sha256sum > "$OUT/source_files.sha256"
  sha256sum "$CSV" "$DINO" > "$OUT/input.sha256"
}
metric() {
  tr '\r' '\n' < "$1" | rg '^\[E1\] train [0-9]' | head -n 1
}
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

record_source
ref_metric=$(metric "$REF")
[[ -n "$ref_metric" ]] || { log "BLOCKED: missing canonical E1 reference"; exit 2; }
printf 'reference_current_skip_e1=%s\n' "$ref_metric" | tee "$OUT/metrics.txt"

SKIP="$OUT/a_skip_repeat_e1"
mkdir -p "$SKIP"
log "START A: current-source skip→skip E1 repeat"
PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  train_cmd "$SKIP" > "$SKIP/training.stdout.log" 2>&1
skip_metric=$(metric "$SKIP/training.stdout.log")
printf 'repeat_skip_e1=%s\n' "$skip_metric" | tee -a "$OUT/metrics.txt"
if [[ "$skip_metric" != "$ref_metric" ]]; then
  log "FAIL A: current skip→skip E1 differs; B force-prepass is not interpretable and will not run"
  exit 3
fi
log "PASS A: current skip→skip E1 exact formatted match"

FORCE="$OUT/b_force_prepass_e1"
mkdir -p "$FORCE"
log "START B: forced full M=C pre-pass→E1"
PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False DAVPT_SEMANTIC_PREPASS_MODE=force \
  train_cmd "$FORCE" > "$FORCE/training.stdout.log" 2>&1
force_metric=$(metric "$FORCE/training.stdout.log")
printf 'force_prepass_e1=%s\n' "$force_metric" | tee -a "$OUT/metrics.txt"
if [[ "$force_metric" != "$skip_metric" ]]; then
  log "FAIL B: forced M=C pre-pass changes E1"
  exit 4
fi
log "PASS B: forced M=C pre-pass and skip have exact formatted E1 match"
printf 'PASS %s\n' "$(now)" > "$OUT/complete"

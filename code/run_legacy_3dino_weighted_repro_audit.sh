#!/usr/bin/env bash
# Reproduce the pre-DA-VPT 3DINO W24 weighted/focal control twice at E1.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
PY="/network-volume/hungph-data/mri_venv/bin/python"
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"
OLD="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_3dino_decision4/dino_v3_w24_focal/training_log.txt"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/legacy_3dino_weighted_repro_audit_20260817"
mkdir -p "$OUT"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { printf '[%s] %s\n' "$(now)" "$*" | tee -a "$OUT/audit.log"; }
metric() { tr '\r' '\n' < "$1" | sed -E 's/^.* - (\[E1\] train [0-9].*)$/\1/' | rg '^\[E1\] train [0-9]' | head -n 1; }
train_cmd() {
  "$PY" -m densetransformer_3dino.train \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$1" --pretrained_path "$DINO" \
    --mode ordinal --epochs 30 --stop_after_epoch 1 --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 \
    --focal_gamma 1.2 --loss focal --ordinal_weight 0 --dense_mix weighted_sum --window 0 \
    --conv_dim 16 --dropout_adapter .3 --prompt_mode none --seed 42 --early_stop_metric accuracy --amp
}
run_one() {
  local name="$1" dir="$OUT/$1"
  mkdir -p "$dir"
  log "START $name"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    train_cmd "$dir" > "$dir/training.stdout.log" 2>&1
  local line
  line=$(metric "$dir/training.stdout.log")
  [[ -n "$line" ]] || { log "BLOCKED $name: no E1 metric"; return 1; }
  printf '%s=%s\n' "$name" "$line" | tee -a "$OUT/metrics.txt"
  log "DONE $name"
}

find "$BASE/common" "$BASE/densetransformer_3dino" -type f -name '*.py' -print0 |
  sort -z | xargs -0 sha256sum > "$OUT/source_files.sha256"
sha256sum "$CSV" "$DINO" > "$OUT/input.sha256"
printf 'historical=%s\n' "$(metric "$OLD")" | tee "$OUT/metrics.txt"
run_one legacy_weighted_nonstrict_a_e1
run_one legacy_weighted_nonstrict_b_e1
printf 'DONE %s\n' "$(now)" > "$OUT/complete"

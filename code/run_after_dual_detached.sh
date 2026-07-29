#!/usr/bin/env bash
# Detached continuation after the E15 dual reproducibility controls.
# Intentionally skips the known-broken E15->E20 resume phase, runs the solo
# E1->E15 control, then waits for the audited native-3DINO/v3 pair launcher.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/repro_concurrency"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITB="/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"
SOLO="$OUT/solo"

mkdir -p "$SOLO"
cd "$CODE/baselines"

if [[ ! -f "$SOLO/.e15_complete" ]]; then
  echo "[$(date -u '+%F %T UTC')] START solo E1-E15 (resume deliberately disabled)"
  PYTHONPATH="$SITE:$CODE:$CODE/baselines" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m densetransformer.train \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$SOLO" \
    --pretrained_path "$VITB" --mode ordinal \
    --epochs 30 --stop_after_epoch 15 --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 \
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
    --seed 42 --early_stop_metric accuracy --amp >"$OUT/solo.log" 2>&1
  touch "$SOLO/.e15_complete"
  echo "[$(date -u '+%F %T UTC')] DONE solo E15"
else
  echo "[$(date -u '+%F %T UTC')] SKIP solo (E15 already complete)"
fi

"$PYTHON" "$CODE/update_hungph_results.py" || true

# The marker is created only after the native-3DINO/v3 implementation passes
# its equivalence/configuration smoke checks.  Waiting here keeps the detached
# supervisor alive without launching another mislabeled v4-core experiment.
READY="$OUT/V3LEGACY_3DINO_READY"
echo "[$(date -u '+%F %T UTC')] WAIT audited v3legacy-3DINO launcher: $READY"
while [[ ! -f "$READY" ]]; do
  sleep 30
done

echo "[$(date -u '+%F %T UTC')] START audited v3legacy-3DINO pair"
exec bash "$CODE/run_v3legacy_3dino_pair.sh"

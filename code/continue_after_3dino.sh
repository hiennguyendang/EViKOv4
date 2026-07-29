#!/usr/bin/env bash
# Wait for both current controls, backfill macro AUC, then run reproducibility controls.
set -u

ROOT="/network-volume/hungph-data/evk"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
BASE="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_targeted_ablation"
LOG="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/continuation_after_3dino.log"

for name in v3_3dino_focal v3_3dino_ordinal; do
  while [[ ! -f "$BASE/$name/test_metrics.json" ]]; do
    sleep 60
  done
done

echo "[$(date -u '+%F %T UTC')] both 3DINO controls complete; starting AUC backfill" >>"$LOG"
PYTHONPATH="$ROOT/code:$ROOT/code/baselines" "$PYTHON" "$ROOT/code/backfill_auc.py" >>"$LOG" 2>&1 || exit 1
echo "[$(date -u '+%F %T UTC')] AUC backfill complete; starting repro controls" >>"$LOG"
bash "$ROOT/code/run_densetransformer_repro_concurrency.sh" >>"$LOG" 2>&1

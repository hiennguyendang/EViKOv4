#!/usr/bin/env bash
# Wait for the DA-VPT sweep to release the GPU, then full-test every surviving
# best_acc/best_kappa pair in the protocol root. Safe to launch detached.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
PROTOCOL="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42"
DAVPT="$PROTOCOL/davpt_3dino_w24"
H1="$DAVPT/runs/H1_final_winner_beta100_lambda020"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
EVALUATOR="$ROOT/code/backfill_dual_checkpoint_artifacts.py"
UPDATER="$ROOT/code/update_hungph_results.py"
LOG="$PROTOCOL/dual_checkpoint_evaluation.log"
PID_FILE="$PROTOCOL/dual_checkpoint_evaluation.pid"
LOCK_FILE="$PROTOCOL/dual_checkpoint_evaluation.lock"
POLL_SECONDS="${DUAL_EVAL_POLL_SECONDS:-30}"

mkdir -p "$PROTOCOL"
exec 9>"$LOCK_FILE"
flock -n 9 || { echo "dual-checkpoint evaluation coordinator already running"; exit 1; }
printf '%s\n' "$$" >"$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT
trap 'exit 0' INT TERM

utc_now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(utc_now)] $*" | tee -a "$LOG"; }

h1_complete() {
  [[ -s "$H1/meta.json" && -s "$H1/best_acc.pt" && -s "$H1/best_kappa.pt" \
     && -s "$H1/test_evaluation/test_metrics.json" \
     && -s "$H1/final_weight_probe.json" ]]
}

training_live() {
  pgrep -f -- '[d]ensetransformer_3dino.train.*protocol_bs8_amp_nw8_seed42' \
    >/dev/null 2>&1
}

log "WAITING for H1 completion and exclusive GPU access"
while ! h1_complete || training_live; do
  sleep "$POLL_SECONDS"
done

log "START full dual-checkpoint evaluation"
cd "$ROOT"
set +e
PYTHONPATH="$ROOT/code:$ROOT/code/baselines" \
  "$PYTHON" "$EVALUATOR" --root "$PROTOCOL" --workers 4 --checkpoint both >>"$LOG" 2>&1
rc=$?
set -e
"$PYTHON" "$UPDATER" >>"$LOG" 2>&1 || true
if ((rc != 0)); then
  log "FAILED dual-checkpoint evaluation rc=$rc"
  exit "$rc"
fi
log "COMPLETE full dual-checkpoint evaluation"

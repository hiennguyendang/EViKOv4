#!/usr/bin/env bash
# Active G1 continues while its stopped parent cannot race into the old G2.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
MASTER="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/phase1_master"
OUT="$MASTER/phase2_continuous"
RUN="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/runs/phase2_priority_g1_attnpool_both_noshare_no_base"
OLD_PID="2002219"
LOCK="$OUT/phase2.lock"
LOG="$OUT/minimal_g_handoff.log"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now)] $*" >> "$LOG"; }
complete() { [[ -s "$RUN/meta.json" && -s "$RUN/best_acc.pt" && -s "$RUN/best_kappa.pt" && -s "$RUN/test_metrics.json" ]]; }

log "handoff armed; parent=$OLD_PID stopped while G1 finishes"
until complete; do sleep 15; done
log "G1 complete; retiring stopped parent $OLD_PID"
if kill -0 "$OLD_PID" 2>/dev/null; then kill -KILL "$OLD_PID"; fi
for _ in $(seq 1 20); do kill -0 "$OLD_PID" 2>/dev/null || break; sleep 1; done
if [[ -f "$LOCK" ]]; then
  lock_pid=$(tr -d '[:space:]' < "$LOCK" || true)
  [[ "$lock_pid" == "$OLD_PID" ]] || { log "BLOCKED lock owner changed: $lock_pid"; exit 1; }
  rm -f "$LOCK"
fi
log "starting minimal G2-scalar → G3-scalar → G4-no-replace queue"
exec env PHASE2_GENERATOR_PRIORITY_ONLY=1 PHASE2_GENERATOR_MINIMAL_ONLY=1 \
  bash "$ROOT/code/run_phase2_continuous.sh" --resume-master "$MASTER"

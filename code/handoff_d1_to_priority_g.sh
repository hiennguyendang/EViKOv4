#!/usr/bin/env bash
# Detached boundary hand-off: current scheduler is SIGSTOP'd while its active
# D1 child finishes, so it cannot race into the old D1-next node.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
MASTER="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/phase1_master"
OUT="$MASTER/phase2_continuous"
RUN="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/runs/phase2_d1_m3_cls"
OLD_PID="1509401"
LOG="$OUT/priority_handoff.log"
LOCK="$OUT/phase2.lock"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now)] $*" >> "$LOG"; }
complete() { [[ -s "$RUN/meta.json" && -s "$RUN/best_acc.pt" && -s "$RUN/best_kappa.pt" && -s "$RUN/test_evaluation/test_metrics.json" ]]; }

log "handoff armed; old scheduler=$OLD_PID remains stopped while active D1 finishes"
until complete; do sleep 15; done
log "active D1 complete; retiring stopped scheduler $OLD_PID"
if kill -0 "$OLD_PID" 2>/dev/null; then kill -KILL "$OLD_PID"; fi
for _ in $(seq 1 20); do kill -0 "$OLD_PID" 2>/dev/null || break; sleep 1; done
if [[ -f "$LOCK" ]]; then
  lock_pid=$(tr -d '[:space:]' < "$LOCK" || true)
  [[ "$lock_pid" == "$OLD_PID" ]] || { log "BLOCKED lock owner changed: $lock_pid"; exit 1; }
  rm -f "$LOCK"
fi
log "starting priority scheduler"
exec env PHASE2_GENERATOR_PRIORITY_ONLY=1 bash "$ROOT/code/run_phase2_continuous.sh" --resume-master "$MASTER"

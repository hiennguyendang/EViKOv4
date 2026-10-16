#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONTROL_ROOT="$ROOT/output/server_80gb_20261008/queue_control/post_peft_r1_20261010"
RUN_DIR="$ROOT/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_ssl_seed42"
OLD_CONTROLLER_PID=267398
TRAINER_PID=289763
TEE_PID=289764
HANDOFF_LOG="$CONTROL_ROOT/parallel_handoff_20261011.log"
QUEUE_LOG="$CONTROL_ROOT/post_peft_r1_20261011_parallel.log"
PID_FILE="$CONTROL_ROOT/post_peft_r1_20261010.pid"

log() {
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$HANDOFF_LOG"
}

if [[ ! -r "/proc/$TRAINER_PID/cmdline" ]] || \
   ! tr '\0' ' ' < "/proc/$TRAINER_PID/cmdline" | rg -qF "$RUN_DIR"; then
  log "Expected active ResNet18 MoCo trainer PID $TRAINER_PID was not found; leaving controller untouched."
  exit 2
fi
if [[ ! -r "/proc/$OLD_CONTROLLER_PID/cmdline" ]] || \
   ! tr '\0' ' ' < "/proc/$OLD_CONTROLLER_PID/cmdline" | rg -qF "run_post_peft_research_queue_39.sh"; then
  log "Expected current queue controller PID $OLD_CONTROLLER_PID was not found."
  exit 2
fi

if ! kill -STOP "$OLD_CONTROLLER_PID"; then
  log "Could not pause the old queue coordinator; leaving the active trainer untouched."
  exit 2
fi
log "Paused only queue coordinator PID $OLD_CONTROLLER_PID; MoCo trainer PID $TRAINER_PID continues."

while kill -0 "$TRAINER_PID" 2>/dev/null; do
  sleep 30
done
while kill -0 "$TEE_PID" 2>/dev/null; do
  sleep 2
done

required=(encoder_q_only.pt final.pt meta.json checkpoint_manifest.json run_manifest.json)
missing=0
for artifact in "${required[@]}"; do
  if [[ ! -s "$RUN_DIR/$artifact" ]]; then
    log "Pretraining artifact missing after trainer exit: $RUN_DIR/$artifact"
    missing=1
  fi
done
if (( missing != 0 )); then
  log "Pretraining did not pass handoff checks; resuming old coordinator so it can record failure."
  kill -CONT "$OLD_CONTROLLER_PID" 2>/dev/null || true
  exit 1
fi

log "MoCo pretraining artifacts are complete; retiring the paused serial coordinator."
kill -KILL "$OLD_CONTROLLER_PID" 2>/dev/null || true
for _ in {1..30}; do
  if ! kill -0 "$OLD_CONTROLLER_PID" 2>/dev/null; then break; fi
  sleep 1
done
if kill -0 "$OLD_CONTROLLER_PID" 2>/dev/null; then
  log "Old coordinator PID $OLD_CONTROLLER_PID did not exit; not starting another queue."
  exit 3
fi

lock_ready=0
for _ in {1..60}; do
  if flock -n "$CONTROL_ROOT/queue.lock" -c true; then
    lock_ready=1
    break
  fi
  sleep 1
done
if (( lock_ready == 0 )); then
  log "Queue lock did not become available; not starting a second controller."
  exit 3
fi

if pgrep -af '[/]code/(baselines|post_peft)/.*train[^/]*\.py' >/dev/null; then
  log "Another trainer remains active; not starting the parallel queue."
  pgrep -af '[/]code/(baselines|post_peft)/.*train[^/]*\.py' | tee -a "$HANDOFF_LOG" || true
  exit 3
fi

nohup setsid env EVK_80GB_PYTHON=/usr/bin/python3 \
  bash "$ROOT/code/run_post_peft_research_queue_39.sh" \
  > "$QUEUE_LOG" 2>&1 < /dev/null &
new_pid=$!
printf '%s\n' "$new_pid" > "$PID_FILE"
log "Started parallel post-PEFT controller PID $new_pid; log=$QUEUE_LOG"

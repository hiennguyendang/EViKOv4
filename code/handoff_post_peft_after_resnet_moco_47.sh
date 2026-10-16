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
PID_FILE="$CONTROL_ROOT/post_peft_r1_20261011.pid"
QUEUE_SCRIPT="$ROOT/code/run_post_peft_research_queue_47.sh"

log() {
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$HANDOFF_LOG"
}

pid_live() {
  local state
  state="$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' ' || true)"
  [[ -n "$state" && "$state" != Z* && "$state" != X* ]]
}

cmdline_has() {
  [[ -r "/proc/$1/cmdline" ]] && tr '\0' ' ' < "/proc/$1/cmdline" | rg -qF "$2"
}

if pid_live "$TRAINER_PID"; then
  if ! cmdline_has "$TRAINER_PID" "$RUN_DIR"; then
    log "PID $TRAINER_PID is live but is not the expected MoCo trainer; leaving it untouched."
    exit 2
  fi
else
  log "MoCo PID $TRAINER_PID has exited (zombie PIDs count as exited); checking saved artifacts."
fi

if ! cmdline_has "$OLD_CONTROLLER_PID" "run_post_peft_research_queue_39.sh"; then
  log "Expected old queue controller PID $OLD_CONTROLLER_PID was not found; not starting another controller."
  exit 2
fi

while pid_live "$TRAINER_PID"; do
  sleep 30
done
while pid_live "$TEE_PID"; do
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
  log "MoCo handoff checks failed; resuming old coordinator to record the failure."
  kill -CONT "$OLD_CONTROLLER_PID" 2>/dev/null || true
  exit 1
fi

log "MoCo pretraining artifacts are complete; retiring the paused serial coordinator."
kill -KILL "$OLD_CONTROLLER_PID" 2>/dev/null || true
for _ in {1..30}; do
  if ! pid_live "$OLD_CONTROLLER_PID"; then break; fi
  sleep 1
done
if pid_live "$OLD_CONTROLLER_PID"; then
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

if [[ -e "$QUEUE_LOG" || -e "$PID_FILE" ]]; then
  log "Target queue log or PID file already exists; preserving it and refusing a duplicate launch."
  exit 4
fi

nohup setsid env EVK_80GB_PYTHON=/usr/bin/python3 \
  bash "$QUEUE_SCRIPT" > "$QUEUE_LOG" 2>&1 < /dev/null &
new_pid=$!
printf '%s\n' "$new_pid" > "$PID_FILE"
log "Started 47-run parallel post-PEFT controller PID $new_pid; log=$QUEUE_LOG"

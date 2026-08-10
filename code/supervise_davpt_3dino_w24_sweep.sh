#!/usr/bin/env bash
# Keep the gated DA-VPT sweep moving after an unexpected launcher exit.
# Training processes are never duplicated: the launcher owns a flock and this
# supervisor waits for any orphaned training process before attempting resume.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24"
RUNS="$OUT/runs"
MASTER_SCRIPT="$ROOT/code/run_davpt_3dino_w24_sweep.sh"
RESULTS_WATCHER="$ROOT/code/watch_davpt_3dino_w24_results.sh"
MASTER_LOG="$OUT/sweep.master.log"
SUPERVISOR_LOG="$OUT/sweep.supervisor.log"
MASTER_PID_FILE="$OUT/sweep.master.pid"
SUPERVISOR_PID_FILE="$OUT/sweep.supervisor.pid"
SUPERVISOR_LOCK="$OUT/sweep.supervisor.lock"
RESULTS_LOG="$OUT/results_watcher.log"
POLL_SECONDS="${DAVPT_SUPERVISOR_POLL_SECONDS:-60}"
MAX_FAST_RESTARTS="${DAVPT_SUPERVISOR_MAX_FAST_RESTARTS:-3}"

mkdir -p "$OUT"
exec 9>"$SUPERVISOR_LOCK"
flock -n 9 || { echo "DA-VPT sweep supervisor already running" >&2; exit 1; }
printf '%s\n' "$$" >"$SUPERVISOR_PID_FILE"
trap 'rm -f "$SUPERVISOR_PID_FILE"' EXIT
trap 'exit 0' INT TERM

utc_now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(utc_now)] $*" >>"$SUPERVISOR_LOG"; }

pid_is_live_master() {
  [[ -s "$MASTER_PID_FILE" ]] || return 1
  local pid state cmdline
  pid=$(cat "$MASTER_PID_FILE")
  [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/stat" ]] || return 1
  state=$(awk '{print $3}' "/proc/$pid/stat")
  [[ "$state" != Z ]] || return 1
  cmdline=$(tr '\0' ' ' <"/proc/$pid/cmdline")
  [[ "$cmdline" == *"run_davpt_3dino_w24_sweep.sh --execute"* ]]
}

training_is_live() {
  pgrep -f -- '[d]ensetransformer_3dino.train.*davpt_3dino_w24/runs/' \
    >/dev/null 2>&1
}

sweep_is_complete() {
  local h1="$RUNS/H1_final_winner_beta100_lambda020"
  [[ -s "$h1/meta.json" && -s "$h1/test_evaluation/test_metrics.json" \
     && -s "$h1/best_acc.pt" && -s "$h1/best_kappa.pt" \
     && -s "$h1/final_weight_probe.json" ]] \
    && grep -q 'MASTER COMPLETE' "$MASTER_LOG"
}

results_watcher_is_live() {
  pgrep -f -- '^bash code/watch_davpt_3dino_w24_results.sh$' >/dev/null 2>&1
}

start_results_watcher() {
  cd "$ROOT"
  nohup setsid bash code/watch_davpt_3dino_w24_results.sh \
    >>"$RESULTS_LOG" 2>&1 < /dev/null &
  log "results watcher launched pid=$!"
}

start_master() {
  cd "$ROOT"
  nohup setsid bash code/run_davpt_3dino_w24_sweep.sh --execute \
    >>"$MASTER_LOG" 2>&1 < /dev/null &
  log "sweep master resume launched pid=$!"
}

log "supervisor started pid=$$ poll=${POLL_SECONDS}s"
fast_restarts=0
while :; do
  if sweep_is_complete; then
    log "sweep complete; supervisor exiting"
    exit 0
  fi

  if ! results_watcher_is_live; then
    start_results_watcher
  fi

  if pid_is_live_master; then
    # A master that reaches active training has recovered past orchestration.
    if training_is_live; then
      fast_restarts=0
    fi
  elif training_is_live; then
    log "master absent but training still active; waiting before safe resume"
  else
    if ((fast_restarts >= MAX_FAST_RESTARTS)); then
      log "ERROR master failed ${fast_restarts} times without reaching training; refusing restart loop"
      exit 1
    fi
    fast_restarts=$((fast_restarts + 1))
    log "master absent and sweep incomplete; safe resume attempt ${fast_restarts}/${MAX_FAST_RESTARTS}"
    start_master
  fi

  sleep "$POLL_SECONDS"
done

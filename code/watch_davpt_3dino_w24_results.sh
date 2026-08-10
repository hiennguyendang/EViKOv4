#!/usr/bin/env bash
# Compatibility watcher for an already-running sweep master. New launcher
# invocations call the updater directly; this watcher covers the current master
# whose Bash function definitions were loaded before that change.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24"
RUNS="$OUT/runs"
UPDATER="$ROOT/code/update_hungph_results.py"
MASTER_PID_FILE="$OUT/sweep.master.pid"
WATCH_PID_FILE="$OUT/results_watcher.pid"
LOCK_FILE="$OUT/results_watcher.lock"

mkdir -p "$OUT"
exec 9>"$LOCK_FILE"
flock -n 9 || { echo "results watcher already running" >&2; exit 1; }
printf 'F%s\n' "$$" >"$WATCH_PID_FILE"
trap 'rm -f "$WATCH_PID_FILE"' EXIT
trap 'exit 0' INT TERM

fingerprint() {
  find "$RUNS" -type f \
    \( -name training_log.txt -o -name meta.json -o -name test_metrics.json \
       -o -name protocol_deviation.json -o -name final_weight_probe.json \) \
    -printf '%p %s %T@\n' 2>/dev/null | sort | sha256sum | awk '{print $1}'
}

master_alive() {
  [[ -s "$MASTER_PID_FILE" ]] || return 1
  local pid
  pid=$(cat "$MASTER_PID_FILE")
  [[ -r "/proc/$pid/stat" ]] || return 1
  [[ $(awk '{print $3}' "/proc/$pid/stat") != Z ]]
}

previous=""
while :; do
  current=$(fingerprint)
  if [[ "$current" != "$previous" ]]; then
    "$PYTHON" "$UPDATER"
    previous="$current"
  fi
  if ! master_alive; then
    "$PYTHON" "$UPDATER"
    exit 0
  fi
  sleep 60
done

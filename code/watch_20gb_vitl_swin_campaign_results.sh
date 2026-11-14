#!/usr/bin/env bash
set -euo pipefail

ROOT=${EVK_ROOT:-/network-volume/evk}
PY=${EVK_PYTHON:-$ROOT/.venv/bin/python}
OUT_ROOT=${EVK_20GB_VITL_SWIN_OUTPUT_ROOT:-$ROOT/output/20gb_vitl_swin_20261030}
INTERVAL=${EVK_LIVE_RESULTS_INTERVAL:-60}
ONCE=0

while (($#)); do
  case "$1" in
    --once) ONCE=1 ;;
    -h|--help)
      echo "Usage: $0 [--once]"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

export EVK_ROOT="$ROOT"
export EVK_20GB_VITL_SWIN_OUTPUT_ROOT="$OUT_ROOT"

refresh() {
  "$PY" "$ROOT/code/update_20gb_vitl_swin_campaign_results.py"
}

if (( ONCE )); then
  refresh
  exit 0
fi

PID_FILE="$OUT_ROOT/campaign.watcher.pid"
printf 'pid=%s\n' "$$" > "$PID_FILE"
cleanup_pid() {
  if [[ -r "$PID_FILE" ]] && [[ "$(cat "$PID_FILE")" == "pid=$$" ]]; then
    rm -f "$PID_FILE"
  fi
}
trap cleanup_pid EXIT
trap 'exit 0' INT TERM

while :; do
  refresh
  lock_pid=""
  if [[ -r "$OUT_ROOT/.campaign.lock/pid" ]]; then
    lock_value=$(cat "$OUT_ROOT/.campaign.lock/pid")
    lock_pid=${lock_value#pid=}
  fi
  if [[ ! "$lock_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$lock_pid" 2>/dev/null; then
    exit 0
  fi
  sleep "$INTERVAL"
done

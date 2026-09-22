#!/usr/bin/env bash
# Refresh the current-server live result table without touching the historical table.
set -euo pipefail

ROOT="${EVK_ROOT:-/network-volume/evk}"
PY="${EVK_PYTHON:-$ROOT/.venv/bin/python}"
INTERVAL="${EVK_LIVE_RESULTS_INTERVAL:-60}"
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

refresh() {
  "$PY" "$ROOT/code/update_migration_live_results.py"
}

if (( ONCE )); then
  refresh
  exit 0
fi

while true; do
  refresh
  sleep "$INTERVAL"
done

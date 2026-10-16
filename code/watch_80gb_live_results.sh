#!/usr/bin/env bash
# Refresh only the 80GB block in the shared Markdown results file.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${EVK_RESULTS_PYTHON:-python3}"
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
  "$PY" "$SCRIPT_DIR/update_80gb_live_results.py"
}

if (( ONCE )); then
  refresh
  exit 0
fi

while true; do
  refresh
  sleep "$INTERVAL"
done

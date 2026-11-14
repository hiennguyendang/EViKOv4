#!/usr/bin/env bash
set -euo pipefail

EVK_ROOT=${EVK_ROOT:-/network-volume/evk}
EVK_PYTHON=${EVK_PYTHON:-$EVK_ROOT/.venv/bin/python}
EVK_OUT_ROOT=${EVK_OUT_ROOT:-$EVK_ROOT/output/20gb_vitl_swin_20261030}
PID_FILE="$EVK_OUT_ROOT/campaign.a1_multiseed.launch.pid"
INTERVAL=${EVK_LIVE_RESULTS_INTERVAL:-60}

while [[ -r "$PID_FILE" ]]; do
  read -r owner < "$PID_FILE"
  owner_pid=${owner#pid=}
  if [[ ! "$owner_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$owner_pid" 2>/dev/null; then
    break
  fi
  "$EVK_PYTHON" "$EVK_ROOT/code/update_20gb_vitl_swin_campaign_results.py"
  sleep "$INTERVAL"
done

"$EVK_PYTHON" "$EVK_ROOT/code/update_20gb_vitl_swin_campaign_results.py"

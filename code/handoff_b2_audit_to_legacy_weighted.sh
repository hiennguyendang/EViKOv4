#!/usr/bin/env bash
# Detached serial hand-off; it never starts if the preceding audit did not finish.
set -euo pipefail
ROOT="/network-volume/hungph-data/evk"
PREV="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/b2_historical_gap_audit_20260817"
PID="2212817"
while [[ ! -f "$PREV/complete" ]]; do
  # A detached parent can remain a zombie after completion; completion is the
  # authoritative hand-off condition, not kill -0 on its stale PID.
  if ! kill -0 "$PID" 2>/dev/null; then exit 1; fi
  sleep 15
done
exec bash "$ROOT/code/run_legacy_3dino_weighted_repro_audit.sh"

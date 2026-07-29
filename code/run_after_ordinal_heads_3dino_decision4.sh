#!/usr/bin/env bash
# Detached gate: the four 3DINO decision runs start only after CORAL and CORN finish testing.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
BASE="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/ordinal_heads"
for name in densetransformer_coral densetransformer_corn; do
  metric="$BASE/$name/test_evaluation/test_metrics.json"
  echo "[$(date -u '+%F %T UTC')] WAIT $metric"
  while [[ ! -f "$metric" ]]; do sleep 60; done
done
echo "[$(date -u '+%F %T UTC')] CORAL+CORN complete; starting 3DINO decision-4"
exec bash "$ROOT/code/run_v3legacy_3dino_decision4.sh"

#!/usr/bin/env bash
# Detached gate: launch the two DenseTransformer ordinal heads only after both
# audited native-3DINO runs have complete test artifacts.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
BASE="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_backbone_swap"
for name in v3legacy_3dino_focal v3legacy_3dino_focal_ord01; do
  metric="$BASE/$name/test_evaluation/test_metrics.json"
  echo "[$(date -u '+%F %T UTC')] WAIT $metric"
  while [[ ! -f "$metric" ]]; do sleep 60; done
done
echo "[$(date -u '+%F %T UTC')] 3DINO pair complete; starting CORAL+CORN"
exec bash "$ROOT/code/run_densetransformer_ordinal_pair.sh"

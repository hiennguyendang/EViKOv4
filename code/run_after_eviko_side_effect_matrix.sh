#!/usr/bin/env bash
set -euo pipefail
ROOT=/network-volume/hungph-data/evk
M="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/eviko_side_effect_matrix_20260817"
# The FP32 pair is the final active matrix item; wait for its B result.
while [[ ! -f "$M/strict_nw0_fp32_b/exit_status.txt" ]]; do sleep 20; done
exec bash "$ROOT/code/run_eviko_gpu_control_matrix.sh"

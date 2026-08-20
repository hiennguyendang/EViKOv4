#!/usr/bin/env bash
# Controlled handoff: never overlap audit matrix with the active G1 replay.
set -euo pipefail
ROOT=/network-volume/hungph-data/evk
G1="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/eviko_g1_strict_replay_audit_20260817"
while [[ ! -f "$G1/RESULT.txt" ]]; do
  sleep 20
done
grep -qx 'PASS: strict_a and strict_b have identical E1 summaries and complete last.pt semantics.' "$G1/RESULT.txt"
exec bash "$ROOT/code/run_eviko_side_effect_matrix.sh"

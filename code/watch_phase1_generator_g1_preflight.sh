#!/usr/bin/env bash
# Wait for the non-generator Phase-1 prefix, then perform G1's GPU preflight
# before admitting the generator extension.  This prevents a completed prefix
# from leaving the persistent Phase-1 master idle or from launching untested G1.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
PY="/network-volume/hungph-data/mri_venv/bin/python"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814"
MASTER="$OUT/phase1_master"
RUN6="$OUT/runs/phase1_run6_3dino_davpt_only_g2"
PREFLIGHT="$OUT/preflight/phase1_generator_g1_v2"
LOG="$MASTER/generator_g1_watch.log"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now)] $*" | tee -a "$LOG"; }
complete() {
  [[ -s "$1/meta.json" && -s "$1/best_acc.pt" && -s "$1/best_kappa.pt" && -s "$1/test_evaluation/test_metrics.json" ]]
}

mkdir -p "$MASTER"
if [[ -s "$MASTER/generator_g1_watch.lock" ]]; then
  log "KEEP existing G1 preflight watcher"
  exit 0
fi
printf '%s\n' "$$" >"$MASTER/generator_g1_watch.lock"
trap 'rm -f "$MASTER/generator_g1_watch.lock"' EXIT

log "WAIT Run-6 completion before exclusive G1 preflight"
while ! complete "$RUN6"; do sleep 60; done
log "START G1 preflight after Run-6 completion"

# The Python script accepts this output location through its constant only after
# copy-free override; use a clean v2 directory by setting the supported env var.
PHASE1_G1_PREFLIGHT_OUT="$PREFLIGHT" \
PYTHONPATH="$ROOT/code" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
"$PY" "$ROOT/code/preflight_phase1_generator_g1.py" >>"$LOG" 2>&1

[[ -s "$PREFLIGHT/PASS" ]] || { log "BLOCKED G1 preflight exited without PASS"; exit 1; }
printf 'PASS %s\n' "$(now)" >"$MASTER/generator_phase1_ready"
log "PASS G1 preflight; released Phase-1 generator extension"

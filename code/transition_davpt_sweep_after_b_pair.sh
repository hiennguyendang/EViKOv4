#!/usr/bin/env bash
# Wait for the two already-running Gate-1 jobs, retire the SIGSTOP'ed old
# master, and relaunch with semantic pre-pass skip/cache support.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24"
RUNS="$OUT/runs"
LOG="$OUT/prepass_cache_transition.log"
OLD_MASTER="${OLD_MASTER:-64200}"

utc_now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(utc_now)] $*" >>"$LOG"; }

complete() {
  local run="$1" dir
  dir="$RUNS/$run"
  [[ -s "$dir/meta.json" && -s "$dir/test_evaluation/test_metrics.json" \
     && -s "$dir/best_acc.pt" && -s "$dir/best_kappa.pt" ]]
}

alive() {
  local run="$1" dir
  dir="$RUNS/$run"
  pgrep -f -- "[d]ensetransformer_3dino.train.*--out_dir $dir( |$)" >/dev/null 2>&1
}

log "transition watcher started; waiting for B1_c025 and B2_c050"
while ! complete B1_c025 || ! complete B2_c050; do
  for run in B1_c025 B2_c050; do
    if ! complete "$run" && ! alive "$run"; then
      log "FAILED: $run stopped without complete dual-checkpoint artifacts"
      exit 1
    fi
  done
  sleep 60
done

log "both Gate-1 runs complete; retiring old stopped master pid=$OLD_MASTER"
if [[ -r "/proc/$OLD_MASTER/stat" ]]; then
  kill -KILL "$OLD_MASTER"
fi
sleep 2

log "launching cache-aware master; completed A1/B1/B2 will be hash-checked and skipped"
cd "$ROOT"
nohup setsid bash code/run_davpt_3dino_w24_sweep.sh --execute \
  >>"$OUT/sweep.master.log" 2>&1 < /dev/null &
new_master=$!
printf '%s\n' "$new_master" >"$OUT/cache_aware_master.launch.pid"
log "cache-aware master launched pid=$new_master"

#!/usr/bin/env bash
# Reload the sweep launcher at a safe gate boundary after its already-running
# jobs finish. The caller SIGSTOPs the old master first; training children keep
# running and no next-gate job can be launched from stale in-memory functions.
set -euo pipefail

if (($# < 2)); then
  echo "usage: bash code/reload_davpt_sweep_after_runs.sh OLD_MASTER RUN [RUN ...]" >&2
  exit 2
fi

ROOT="/network-volume/hungph-data/evk"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24"
RUNS_ROOT="$OUT/runs"
LOG="$OUT/launcher_reload.log"
OLD_MASTER="$1"
shift
WAIT_RUNS=("$@")

utc_now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(utc_now)] $*" >>"$LOG"; }

complete() {
  local name="$1" dir
  dir="$RUNS_ROOT/$name"
  [[ -s "$dir/meta.json" && -s "$dir/test_evaluation/test_metrics.json" \
     && -s "$dir/best_acc.pt" && -s "$dir/best_kappa.pt" ]]
}

alive() {
  local name="$1" dir
  dir="$RUNS_ROOT/$name"
  pgrep -f -- "[d]ensetransformer_3dino.train.*--out_dir $dir( |$)" \
    >/dev/null 2>&1
}

launch_fresh_master() {
  cd "$ROOT"
  nohup setsid bash code/run_davpt_3dino_w24_sweep.sh --execute \
    >>"$OUT/sweep.master.log" 2>&1 < /dev/null &
  log "reloaded sweep master launched pid=$!"
}

log "waiting to reload stopped master pid=$OLD_MASTER after: ${WAIT_RUNS[*]}"
while :; do
  all_complete=1
  for name in "${WAIT_RUNS[@]}"; do
    if ! complete "$name"; then
      all_complete=0
      if ! alive "$name"; then
        log "$name stopped incomplete; reloading now so --resume can recover it"
        if [[ -r "/proc/$OLD_MASTER/stat" ]]; then
          kill -KILL "$OLD_MASTER"
        fi
        sleep 2
        launch_fresh_master
        exit 0
      fi
    fi
  done
  ((all_complete == 1)) && break
  sleep 60
done

log "safe boundary reached; all requested runs complete"
if [[ -r "/proc/$OLD_MASTER/stat" ]]; then
  kill -KILL "$OLD_MASTER"
fi
sleep 2
launch_fresh_master

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PY="$(printenv EVK_RESULTS_PYTHON 2>/dev/null || printf '')"
if [[ -z "$PY" ]]; then PY="python3"; fi
INTERVAL="$(printenv EVK_LIVE_RESULTS_INTERVAL 2>/dev/null || printf '')"
if [[ -z "$INTERVAL" ]]; then INTERVAL="60"; fi
OUTPUT_ROOT="$(printenv EVK_IMAGE_INSTANCE_OUTPUT_ROOT 2>/dev/null || printf '')"
if [[ -z "$OUTPUT_ROOT" ]]; then OUTPUT_ROOT="$ROOT/output/3dino_image_instance_r1_seed42"; fi
STATE_DIR="$OUTPUT_ROOT/.live_results_watcher"
QUEUE_SCRIPT="$ROOT/code/run_3dino_image_instance_ablation.sh"
CONTROLLER_SCRIPT="$ROOT/code/resume_3dino_image_instance_queue.sh"

mkdir -p "$STATE_DIR"
exec 9>"$STATE_DIR/watcher.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$STATE_DIR/watcher.pid"
trap 'rm -f "$STATE_DIR/watcher.pid"' EXIT
trap 'exit 0' INT TERM

export EVK_IMAGE_INSTANCE_OUTPUT_ROOT="$OUTPUT_ROOT"
LIVE_MD="$(printenv EVK_LIVE_RESULTS_MD 2>/dev/null || printf '')"
if [[ -z "$LIVE_MD" ]]; then
  LIVE_MD="$ROOT/docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
fi
export EVK_LIVE_RESULTS_MD="$LIVE_MD"
export EVK_QUEUE_SCRIPT="$QUEUE_SCRIPT"
export EVK_IMAGE_INSTANCE_CONTROLLER_SCRIPT="$CONTROLLER_SCRIPT"

queue_active() {
  "$PY" -c 'import glob, os, sys
targets = tuple(
    os.path.basename(os.environ[key]).encode()
    for key in ("EVK_QUEUE_SCRIPT", "EVK_IMAGE_INSTANCE_CONTROLLER_SCRIPT")
)
me = os.getpid()
for path in glob.glob("/proc/[0-9]*/cmdline"):
    try:
        pid = int(path.split("/")[2])
        cmdline = open(path, "rb").read()
        if pid != me and any(target in cmdline for target in targets):
            sys.exit(0)
    except (OSError, ValueError):
        pass
sys.exit(1)'
}

while :; do
  "$PY" "$SCRIPT_DIR/update_3dino_image_instance_live_results.py"
  if ! queue_active; then exit 0; fi
  sleep "$INTERVAL"
done

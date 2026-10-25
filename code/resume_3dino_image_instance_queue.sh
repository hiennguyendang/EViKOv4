#!/usr/bin/env bash
set -euo pipefail

ROOT="/network-volume/EViKO"
OUTPUT_ROOT="$ROOT/output/3dino_image_instance_r1_seed42"
PYTHON_BIN="$ROOT/.venv/bin/python"
FIRST_RUN="3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed42"
RUN_DIR="$OUTPUT_ROOT/$FIRST_RUN"
QUEUE_SOURCE="$ROOT/code/run_3dino_image_instance_ablation.sh"
CONTROLLER_DIR="$OUTPUT_ROOT/controller"
CONTROLLER_LOG="$OUTPUT_ROOT/detached_queue.log"

export EVK_ROOT="$ROOT"
export EVK_PYTHON="$PYTHON_BIN"
export EVK_CSV="$ROOT/data/unified_xray_mri_label.csv"
export EVK_DATA_ROOT="$ROOT/data/SAG_3D_DESS_v2_full/MRI_Numpy"
export EVK_3DINO_CKPT="$ROOT/pretrained/3dino_vit_weights.pth"
export EVK_OUTPUT_ROOT="$OUTPUT_ROOT"
export ALLOW_EXISTING_OUTPUT=1
export PYTHONPATH="$ROOT/code:$ROOT/code/baselines"

mkdir -p "$CONTROLLER_DIR"
exec 9>"$ROOT/output/GPU_TRAIN.lock"
flock -n 9 || {
  echo "GPU_TRAIN.lock is already held; refusing to start another queue" >&2
  exit 2
}
printf '%s\n' "$$" > "$CONTROLLER_DIR/controller.pid"
trap 'rm -f "$CONTROLLER_DIR/controller.pid"' EXIT
trap 'exit 0' INT TERM

"$PYTHON_BIN" - "$QUEUE_SOURCE" "$CONTROLLER_DIR/remaining_queue.sh" "$FIRST_RUN" <<'PY'
import sys
from pathlib import Path

source_path, target_path, first_run = map(Path, sys.argv[1:])
text = source_path.read_text()
first_block = (
    f"run_one {first_run} \\\n"
    "  --adapter_mode v3_legacy_exact \\\n"
    "  --dense_mix concat \\\n"
    "  --prompt_mode dvpt \\\n"
    "  --num_prompts 50 \\\n"
    "  --instance_prompt_mode off\n"
)
if text.count(first_block) != 1:
    raise SystemExit("could not isolate first queue run; refusing to rewrite queue")
guard = (
    f"if [[ ! -f \"$OUTPUT_ROOT/{first_run}/test_evaluation/test_metrics.json\" ]]; then\n"
    f"  echo \"First run {first_run} has no completed test artifact\" >&2\n"
    "  exit 4\n"
    "fi\n"
)
text = text.replace(first_block, guard, 1)
old = '  local -a trainer_args=("' + '$' + '{COMMON_ARGS[@]}" --out_dir "$out_dir" "$@")\n'
new = (
    old
    + '  if [[ -s "$out_dir/last.pt" ]]; then\n'
    '    trainer_args+=(--resume)\n'
    '  elif [[ -n "$(find "$out_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then\n'
    '    echo "Refusing to restart partial run without last.pt: $out_dir" >&2\n'
    '    return 2\n'
    '  fi\n'
)
if text.count(old) != 1:
    raise SystemExit("could not add safe checkpoint resume to remaining queue")
text = text.replace(old, new, 1)
Path(target_path).write_text(text)
PY
chmod +x "$CONTROLLER_DIR/remaining_queue.sh"

if [[ ! -f "$RUN_DIR/test_evaluation/test_metrics.json" ]]; then
  if [[ ! -s "$RUN_DIR/last.pt" ]]; then
    echo "Cannot resume $FIRST_RUN: last.pt is missing or empty" >&2
    exit 3
  fi

  "$PYTHON_BIN" - "$RUN_DIR/last.pt" "$RUN_DIR/resume_event.json" <<'PY'
import datetime
import hashlib
import json
import sys
from pathlib import Path
import torch

checkpoint = Path(sys.argv[1])
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
if not payload.get("optimizer_state_dict") or not payload.get("scheduler_state_dict"):
    raise SystemExit("resume checkpoint lacks optimizer/scheduler state")
if not payload.get("rng_state"):
    raise SystemExit("resume checkpoint lacks RNG state")
event = {
    "event": "resume_after_external_session_termination",
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    "last_completed_epoch": int(payload["epoch"]) + 1,
    "next_epoch": int(payload["epoch"]) + 2,
    "reason": "trainer and queue were terminated with their parent Codex app-server",
    "resume_method": "common.engine.train --resume from last.pt",
}
Path(sys.argv[2]).write_text(json.dumps(event, indent=2) + "\n")
print(
    f"validated resume checkpoint: last completed E{event['last_completed_epoch']}; "
    f"next E{event['next_epoch']}"
)
PY

  "$PYTHON_BIN" - "$RUN_DIR/command.txt" "$RUN_DIR/resume_command.txt" <<'PY'
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
lines = source.splitlines()
if not lines or "--resume" in lines[-1]:
    raise SystemExit("unexpected original command.txt; refusing to synthesize resume command")
lines[-1] += " --resume"
Path(sys.argv[2]).write_text("\n".join(lines) + "\n")
PY

  echo "[RESUME] $FIRST_RUN from last.pt" | tee -a "$CONTROLLER_LOG"
  if bash "$RUN_DIR/resume_command.txt" >> "$CONTROLLER_LOG" 2>&1; then
    test -f "$RUN_DIR/test_evaluation/test_metrics.json"
    printf '0\n' > "$RUN_DIR/return_code.txt"
    echo "[RESUME DONE] $FIRST_RUN" | tee -a "$CONTROLLER_LOG"
  else
    rc=$?
    printf '%s\n' "$rc" > "$RUN_DIR/return_code.txt"
    echo "[RESUME FAILED] $FIRST_RUN rc=$rc" | tee -a "$CONTROLLER_LOG"
    exit "$rc"
  fi
else
  printf '0\n' > "$RUN_DIR/return_code.txt"
  echo "[RESUME SKIP] $FIRST_RUN already has test metrics" | tee -a "$CONTROLLER_LOG"
fi

echo "[QUEUE] starting remaining eight runs serially" | tee -a "$CONTROLLER_LOG"
bash "$CONTROLLER_DIR/remaining_queue.sh" >> "$CONTROLLER_LOG" 2>&1
echo "[QUEUE DONE] all nine runs have completed or were verified" | tee -a "$CONTROLLER_LOG"

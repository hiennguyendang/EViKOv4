#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVK_ROOT=${EVK_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}
EVK_PYTHON=${EVK_PYTHON:-$EVK_ROOT/.venv/bin/python}
EVK_CSV=${EVK_CSV:-/network-volume/data/unified_xray_mri_label.csv}
EVK_DATA_ROOT=${EVK_DATA_ROOT:-/network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy}
EVK_DINO=${EVK_DINO:-/network-volume/pretrained/3dino_vit_weights.pth}
EVK_PROTOCOL_SITE=${EVK_PROTOCOL_SITE:-}
EVK_OUT_ROOT=${EVK_OUT_ROOT:-$EVK_ROOT/output/20gb_vitl_swin_20261030}
LOCK="$EVK_OUT_ROOT/.campaign.lock"
PID_FILE="$EVK_OUT_ROOT/campaign.a1_multiseed.launch.pid"
EXPECTED_CSV_SHA256=b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a

mkdir -p "$EVK_OUT_ROOT"
echo "Waiting for the existing campaign queue lock to clear."

cleanup() {
  local owner=""
  if [[ -r "$LOCK/pid" ]]; then
    read -r owner < "$LOCK/pid"
  fi
  if [[ "$owner" == "pid=$$" ]]; then
    rm -f "$LOCK/pid"
    rmdir "$LOCK" 2>/dev/null || true
  fi
  if [[ -r "$PID_FILE" ]] && [[ "$(cat "$PID_FILE")" == "pid=$$" ]]; then
    rm -f "$PID_FILE"
  fi
}
echo "pid=$$" > "$PID_FILE"
trap cleanup EXIT

while ! mkdir "$LOCK" 2>/dev/null; do
  if [[ -r "$LOCK/pid" ]]; then
    read -r lock_owner < "$LOCK/pid"
    lock_pid=${lock_owner#pid=}
    if [[ "$lock_pid" =~ ^[0-9]+$ ]] && ! kill -0 "$lock_pid" 2>/dev/null; then
      echo "BLOCKED: stale campaign lock owned by dead PID $lock_pid: $LOCK" >&2
      exit 2
    fi
  fi
  sleep 15
done
echo "pid=$$" > "$LOCK/pid"

[[ -x "$EVK_PYTHON" ]] || { echo "BLOCKED: Python is missing: $EVK_PYTHON" >&2; exit 2; }
[[ -f "$EVK_CSV" ]] || { echo "BLOCKED: CSV is missing: $EVK_CSV" >&2; exit 2; }
[[ -d "$EVK_DATA_ROOT" ]] || { echo "BLOCKED: MRI data root is missing: $EVK_DATA_ROOT" >&2; exit 2; }
[[ -f "$EVK_DINO" ]] || { echo "BLOCKED: native 3DINO checkpoint is missing: $EVK_DINO" >&2; exit 2; }

csv_sha=$(sha256sum "$EVK_CSV" | awk '{print $1}')
[[ "$csv_sha" == "$EXPECTED_CSV_SHA256" ]] || {
  echo "BLOCKED: CSV hash mismatch: $csv_sha" >&2
  exit 2
}
dino_sha=$(sha256sum "$EVK_DINO" | awk '{print $1}')
if [[ -r "$EVK_OUT_ROOT/preflight_report.txt" ]]; then
  reference_sha=$(sed -n 's/^checkpoint=3dino_vit_weights.pth sha256=\([0-9a-f]*\).*/\1/p' "$EVK_OUT_ROOT/preflight_report.txt" | head -n 1)
  if [[ -n "$reference_sha" && "$dino_sha" != "$reference_sha" ]]; then
    echo "BLOCKED: native 3DINO checkpoint differs from the campaign preflight." >&2
    exit 2
  fi
fi

PY_PREFIX="$EVK_ROOT/code/baselines:$EVK_ROOT/code"
if [[ -n "$EVK_PROTOCOL_SITE" ]]; then
  PY_PREFIX="$EVK_PROTOCOL_SITE:$PY_PREFIX"
fi

"$EVK_PYTHON" - "$EVK_OUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

out_root = Path(sys.argv[1])
checks = {
    "concat": ("3dino_densebus_concat_davpt_a1_r1_seed42", "concat"),
    "weighted_sum": ("3dino_densebus_weighted_sum_davpt_a1_r1_seed42", "weighted_sum"),
}
for label, (run_name, expected_mix) in checks.items():
    meta_path = out_root / "native_3dino" / run_name / "meta.json"
    meta = json.loads(meta_path.read_text())
    cfg = meta["config"]
    model = meta["model_kwargs"]
    assert cfg["train_bs"] == 8 and cfg["eval_bs"] == 4
    assert cfg["data_pipeline"] == "ijepa_r1" and cfg["seed"] == 42
    assert model["adapter_mode"] == "v3_legacy_exact"
    assert model["dense_mix"] == expected_mix
    assert model["prompt_mode"] == "davpt" and model["num_prompts"] == 5
    assert model["prompt_head_mode"] == "cls" and not model["use_prompt_ml"]
    assert model["validation_selected_only"] is True
    print(f"verified_seed42_reference={label} params={meta['trainable_params']}")
PY

EVK_PROTOCOL_PREFIX=""
if [[ -n "$EVK_PROTOCOL_SITE" ]]; then
  EVK_PROTOCOL_PREFIX="$EVK_PROTOCOL_SITE:"
fi
PYTHONPATH="$EVK_PROTOCOL_PREFIX$PY_PREFIX" "$EVK_PYTHON" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
free, total = torch.cuda.mem_get_info()
print(f"cuda_device={torch.cuda.get_device_name(0)}")
print(f"cuda_free_gib={free / 1024**3:.3f} total_gib={total / 1024**3:.3f}")
PY

{
  echo "campaign=20gb_davpt_a1_multiseed"
  echo "started_at=$(date -Is)"
  echo "python=$EVK_PYTHON"
  echo "csv=$EVK_CSV sha256=$csv_sha"
  echo "data_root=$EVK_DATA_ROOT"
  echo "dino=$EVK_DINO sha256=$dino_sha"
  echo "protocol=train_bs8 eval_bs4 NW4, R1, BF16 AMP, 30 epochs, validation-Accuracy checkpoint selection"
  echo "existing seed42 metadata and configuration verified for concat and weighted_sum"
} | tee "$EVK_OUT_ROOT/a1_multiseed_preflight.txt"

BASE=(
  --csv_path "$EVK_CSV"
  --data_root "$EVK_DATA_ROOT"
  --data_pipeline ijepa_r1
  --mode ordinal
  --train_bs 8
  --eval_bs 4
  --num_workers 4
  --epochs 30
  --patience 10
  --min_epochs_before_early_stop 25
  --lr 1e-4
  --max_lr 3e-4
  --pct_start 0.2
  --weight_decay 0
  --grad_clip 1
  --focal_gamma 1.2
  --early_stop_metric accuracy
  --amp
)

run_one() {
  local mix=$1 seed=$2
  local name="3dino_densebus_${mix}_davpt_a1_r1_seed${seed}"
  local out="$EVK_OUT_ROOT/native_3dino/$name"
  local done="$out/test_evaluation/test_metrics.json"
  if [[ -f "$done" ]]; then
    echo "SKIP complete: $name"
    return 0
  fi
  if [[ -d "$out" ]] && find "$out" -mindepth 1 -maxdepth 1 -print -quit | rg -q .; then
    echo "REVIEW_REQUIRED: refusing to overwrite incomplete run folder: $out" | tee "$out/REVIEW_REQUIRED"
    return 2
  fi
  mkdir -p "$out"
  local command=("$EVK_PYTHON" -m densetransformer_3dino.train "${BASE[@]}"
    --out_dir "$out" --pretrained_path "$EVK_DINO" --seed "$seed"
    --adapter_mode v3_legacy_exact --dense_mix "$mix" --prompt_mode davpt
    --num_prompts 5 --guided_prompts 5 --prompt_head_mode cls
    --validation_selected_only)
  {
    echo "RUN $(date -Is) $name"
    printf '%q ' env PYTHONPATH="$PY_PREFIX" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python "${command[@]}"
    echo
  } | tee -a "$EVK_OUT_ROOT/a1_multiseed_commands.log"
  set +e
  env PYTHONPATH="$PY_PREFIX" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python "${command[@]}" \
    2>&1 | tee "$out/queue.stdout.log"
  local status=${PIPESTATUS[0]}
  set -e
  if (( status != 0 )); then
    if grep -Eiq "out of memory|cuda out|NVML_SUCCESS|CUDACachingAllocator" "$out/queue.stdout.log"; then
      echo "BLOCKED_ADMISSION: trainer failed memory admission; batch remains 8" | tee "$out/BLOCKED_ADMISSION"
    else
      echo "FAILED: trainer exited with status $status" | tee "$out/FAILED"
    fi
    return "$status"
  fi
  [[ -f "$done" ]] || {
    echo "FAILED: trainer exited without test metrics" | tee "$out/FAILED"
    return 1
  }
}

echo "Starting DA-VPT A1 seeds 43–46 for concat and weighted_sum; batch remains 8."
for seed in 43 44 45 46; do
  run_one concat "$seed"
  run_one weighted_sum "$seed"
done
echo "PASS_DAVPT_A1_SEEDS_43_46"

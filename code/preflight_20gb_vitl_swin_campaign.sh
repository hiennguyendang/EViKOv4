#!/usr/bin/env bash
set -euo pipefail

# Static admission check for the 20GB campaign. It never changes batch size and
# never launches a trainer. Model-specific BF16 admission is performed by the
# first real run and must be recorded as BLOCKED_ADMISSION on failure.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVK_ROOT=${EVK_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}
EVK_PYTHON=${EVK_PYTHON:-python}
EVK_OUT_ROOT=${EVK_OUT_ROOT:-$EVK_ROOT/output/20gb_vitl_swin_20261030}
EVK_CSV=${EVK_CSV:?Set EVK_CSV to the validated unified_xray_mri_label.csv}
EVK_DATA_ROOT=${EVK_DATA_ROOT:?Set EVK_DATA_ROOT to the MRI_Numpy root}
EVK_DINO=${EVK_DINO:?Set EVK_DINO to 3dino_vit_weights.pth}
EVK_VITL=${EVK_VITL:?Set EVK_VITL to the ViT-L/16 ImageNet-21k checkpoint}
EVK_SWIN=${EVK_SWIN:?Set EVK_SWIN to supervised_suprem_swinunetr_2100.pth}
EVK_EXPECTED_CSV_SHA256=${EVK_EXPECTED_CSV_SHA256:-b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a}

mkdir -p "$EVK_OUT_ROOT"
REPORT="$EVK_OUT_ROOT/preflight_report.txt"
exec > >(tee "$REPORT") 2>&1

fail() {
  echo "BLOCKED_ADMISSION: $*"
  exit 2
}

echo "campaign=20gb_vitl_swin_20261030"
echo "timestamp=$(date -Is)"
echo "root=$EVK_ROOT"
echo "python=$EVK_PYTHON"
echo "requested_train_batch=8"
echo "requested_eval_batch=4"
echo "requested_train_workers=4"
echo "requested_eval_workers=2"

[[ -d "$EVK_ROOT" ]] || fail "repository root does not exist: $EVK_ROOT"
[[ -x "$EVK_PYTHON" || "$EVK_PYTHON" == "python" || "$EVK_PYTHON" == "python3" ]] || fail "python executable is not executable: $EVK_PYTHON"
[[ -f "$EVK_CSV" ]] || fail "missing CSV: $EVK_CSV"
[[ -d "$EVK_DATA_ROOT" ]] || fail "missing MRI root: $EVK_DATA_ROOT"
[[ -f "$EVK_DINO" ]] || fail "missing native 3DINO checkpoint: $EVK_DINO"
[[ -f "$EVK_VITL" ]] || fail "missing ViT-L/16 checkpoint: $EVK_VITL"
[[ -f "$EVK_SWIN" ]] || fail "missing SuPreM Swin checkpoint: $EVK_SWIN"

CSV_SHA=$(sha256sum "$EVK_CSV" | awk '{print $1}')
echo "csv_sha256=$CSV_SHA"
[[ "$CSV_SHA" == "$EVK_EXPECTED_CSV_SHA256" ]] || fail "CSV hash mismatch: expected $EVK_EXPECTED_CSV_SHA256"
for item in "$EVK_DINO" "$EVK_VITL" "$EVK_SWIN"; do
  echo "checkpoint=$(basename "$item") sha256=$(sha256sum "$item" | awk '{print $1}') bytes=$(stat -c '%s' "$item")"
done

if [[ -r /sys/fs/cgroup/cpu.max ]]; then
  echo "cpu.max=$(cat /sys/fs/cgroup/cpu.max)"
fi
if command -v nproc >/dev/null 2>&1; then
  echo "nproc=$(nproc)"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail "nvidia-smi cannot query the GPU"
else
  fail "nvidia-smi is unavailable; do not launch the 20GB campaign"
fi

PY_PREFIX="$EVK_ROOT/code/baselines:$EVK_ROOT/code"
if [[ -n "${EVK_PROTOCOL_SITE:-}" ]]; then
  PY_PREFIX="$EVK_PROTOCOL_SITE:$PY_PREFIX"
fi
PYTHONPATH="$PY_PREFIX${PYTHONPATH:+:$PYTHONPATH}" \
  "$EVK_PYTHON" - <<'PY'
import importlib
import os
import torch

required = ["torch", "numpy", "einops", "torchio", "focal_loss"]
for name in required:
    importlib.import_module(name)
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is required")
print(f"cuda_device={torch.cuda.get_device_name(0)}")
print(f"cuda_capability={torch.cuda.get_device_capability(0)}")
free_bytes, total_bytes = torch.cuda.mem_get_info()
print(f"cuda_mem_free_gib={free_bytes / 1024**3:.3f}")
print(f"cuda_mem_total_gib={total_bytes / 1024**3:.3f}")
PY

echo "PASS_STATIC_PREFLIGHT"
echo "No batch/worker/model setting was changed by this script."

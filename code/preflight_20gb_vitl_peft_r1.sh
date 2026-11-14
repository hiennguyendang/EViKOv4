#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVK_ROOT=${EVK_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}
EVK_PYTHON=${EVK_PYTHON:?Set EVK_PYTHON to the server's project Python}
EVK_CSV=${EVK_CSV:?Set EVK_CSV to the validated unified label CSV}
EVK_DATA_ROOT=${EVK_DATA_ROOT:?Set EVK_DATA_ROOT to the MRI_Numpy directory}
EVK_DINO=${EVK_DINO:?Set EVK_DINO to the native 3DINO checkpoint}
EVK_VITL=${EVK_VITL:?Set EVK_VITL to the ImageNet-21k ViT-L/16 checkpoint}
EVK_OUT_ROOT=${EVK_OUT_ROOT:-$EVK_ROOT/output/20gb_vitl_peft_r1_20261113}
EVK_PROTOCOL_SITE=${EVK_PROTOCOL_SITE:-}

EXPECTED_CSV_SHA256=b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a
REPORT="$EVK_OUT_ROOT/static_preflight.txt"
PY_PREFIX="$EVK_ROOT/code/baselines:$EVK_ROOT/code"
if [[ -n "$EVK_PROTOCOL_SITE" ]]; then
  PY_PREFIX="$EVK_PROTOCOL_SITE:$PY_PREFIX"
fi

[[ -x "$EVK_PYTHON" ]] || { echo "BLOCKED: Python is missing/not executable: $EVK_PYTHON" >&2; exit 2; }
[[ -f "$EVK_CSV" ]] || { echo "BLOCKED: CSV is missing: $EVK_CSV" >&2; exit 2; }
[[ -d "$EVK_DATA_ROOT" ]] || { echo "BLOCKED: MRI data root is missing: $EVK_DATA_ROOT" >&2; exit 2; }
[[ -f "$EVK_DINO" ]] || { echo "BLOCKED: native 3DINO checkpoint is missing: $EVK_DINO" >&2; exit 2; }
[[ -f "$EVK_VITL" ]] || { echo "BLOCKED: ViT-L checkpoint is missing: $EVK_VITL" >&2; exit 2; }

actual_csv_sha=$(sha256sum "$EVK_CSV" | awk '{print $1}')
[[ "$actual_csv_sha" == "$EXPECTED_CSV_SHA256" ]] || {
  echo "BLOCKED: validated CSV hash mismatch: $actual_csv_sha" >&2
  exit 2
}

mkdir -p "$EVK_OUT_ROOT"
{
  echo "campaign=20gb_vitl_peft_r1_20261113"
  echo "timestamp=$(date -Is)"
  echo "root=$EVK_ROOT"
  echo "python=$EVK_PYTHON"
  echo "python_version=$($EVK_PYTHON --version 2>&1)"
  echo "csv=$EVK_CSV sha256=$actual_csv_sha"
  echo "data_root=$EVK_DATA_ROOT"
  echo "3dino=$EVK_DINO sha256=$(sha256sum "$EVK_DINO" | awk '{print $1}')"
  echo "vitl=$EVK_VITL sha256=$(sha256sum "$EVK_VITL" | awk '{print $1}')"
  echo "git_commit=$(git -C "$EVK_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)"
  echo "git_status_begin"
  git -C "$EVK_ROOT" status --short 2>/dev/null || true
  echo "git_status_end"
  echo "source_hashes_begin"
  sha256sum \
    "$EVK_ROOT/code/baselines/densetransformer/train.py" \
    "$EVK_ROOT/code/baselines/densetransformer/src/model.py" \
    "$EVK_ROOT/code/baselines/densetransformer/preflight_vitl_peft_r1.py" \
    "$EVK_ROOT/code/baselines/densetransformer_3dino/train.py" \
    "$EVK_ROOT/code/baselines/densetransformer_3dino/src/model.py" \
    "$EVK_ROOT/code/baselines/densetransformer_3dino/src/native_peft.py" \
    "$EVK_ROOT/code/baselines/common/config.py" \
    "$EVK_ROOT/code/baselines/common/data.py" \
    "$EVK_ROOT/code/baselines/common/engine.py" \
    "$EVK_ROOT/code/baselines/common/runner.py" \
    "$EVK_ROOT/code/baselines/ijepa/data.py" \
    "$EVK_ROOT/code/run_20gb_vitl_peft_r1_20261113.sh" \
    "$EVK_ROOT/code/update_20gb_vitl_peft_r1_results.py" \
    "$EVK_ROOT/code/update_migration_live_results.py"
  echo "source_hashes_end"
  echo "cpu_visible=$(nproc)"
  if [[ -r /sys/fs/cgroup/cpu.max ]]; then
    echo "cpu_max=$(cat /sys/fs/cgroup/cpu.max)"
  fi
} > "$REPORT"

env PYTHONPATH="$PY_PREFIX" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  EVK_CSV="$EVK_CSV" EVK_DATA_ROOT="$EVK_DATA_ROOT" EVK_DINO="$EVK_DINO" EVK_VITL="$EVK_VITL" \
  "$EVK_PYTHON" - <<'PY' | tee -a "$REPORT"
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

csv_path = Path(os.environ["EVK_CSV"])
data_root = Path(os.environ["EVK_DATA_ROOT"])
frame = pd.read_csv(csv_path)
required = {"mri_path", "kl_grade", "subset"}
missing = sorted(required - set(frame.columns))
if missing:
    raise SystemExit(f"BLOCKED: CSV missing required columns: {missing}")
splits = frame["subset"].astype(str).str.strip().str.lower().value_counts().to_dict()
expected = {"train": 5698, "val": 815, "test": 1636}
if splits != expected:
    raise SystemExit(f"BLOCKED: unexpected split counts: {splits}; expected={expected}")
print(f"csv_rows={len(frame)} splits={splits}")
for split in ("train", "val", "test"):
    row = frame.loc[frame["subset"].astype(str).str.strip().str.lower() == split].iloc[0]
    sample = data_root / str(row["mri_path"])
    if not sample.is_file():
        raise SystemExit(f"BLOCKED: sample referenced by {split} split is missing: {sample}")
    with np.load(sample) as archive:
        if "data" not in archive:
            raise SystemExit(f"BLOCKED: NPZ has no 'data' key: {sample}")
        volume = archive["data"]
    if volume.shape != (120, 160, 160) or volume.dtype != np.uint16:
        raise SystemExit(
            f"BLOCKED: unexpected sample contract for {sample}: "
            f"shape={volume.shape} dtype={volume.dtype}"
        )
    print(f"sample_{split}={sample} shape={volume.shape} dtype={volume.dtype}")

for label, key in (("3dino", "EVK_DINO"), ("vitl", "EVK_VITL")):
    path = Path(os.environ[key])
    digest_builder = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest_builder.update(chunk)
    digest = digest_builder.hexdigest()
    print(f"checkpoint_{label}={path} bytes={path.stat().st_size} sha256={digest}")

if not torch.cuda.is_available():
    raise SystemExit("BLOCKED: CUDA is unavailable")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("BLOCKED: visible GPU does not support BF16")
free, total = torch.cuda.mem_get_info()
print(f"cuda_device={torch.cuda.get_device_name(0)}")
print(f"cuda_free_gib={free / 1024**3:.3f} cuda_total_gib={total / 1024**3:.3f}")
print(f"torch_version={torch.__version__} cuda_runtime={torch.version.cuda}")
PY

echo "PASS_STATIC_PREFLIGHT report=$REPORT"

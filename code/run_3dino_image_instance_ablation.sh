#!/usr/bin/env bash
set -euo pipefail

# Serial R1 queue for the nine confirmed 3DINO prompt ablations.  Set these
# variables on the server; no local data/checkpoint paths are assumed.
ROOT_DIR="${EVK_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${EVK_PYTHON:-/network-volume/evk/.venv/bin/python}"
CSV_PATH="${EVK_CSV:?Set EVK_CSV to the validated unified label CSV}"
DATA_ROOT="${EVK_DATA_ROOT:?Set EVK_DATA_ROOT to the MRI_Numpy root}"
PRETRAINED_PATH="${EVK_3DINO_CKPT:?Set EVK_3DINO_CKPT to the native 3DINO checkpoint}"
OUTPUT_ROOT="${EVK_OUTPUT_ROOT:-$ROOT_DIR/output/3dino_image_instance_r1_seed42}"
export ROOT_DIR PYTHON_BIN CSV_PATH DATA_ROOT PRETRAINED_PATH OUTPUT_ROOT

cd "$ROOT_DIR/code"
export PYTHONPATH="$ROOT_DIR/code:$ROOT_DIR/code/baselines${PYTHONPATH:+:$PYTHONPATH}"

test -f "$CSV_PATH"
test -d "$DATA_ROOT"
test -f "$PRETRAINED_PATH"
mkdir -p "$OUTPUT_ROOT"

SOURCE_MANIFEST="$OUTPUT_ROOT/source.sha256"
SOURCE_TMP="$(mktemp "$OUTPUT_ROOT/.source.sha256.XXXXXX")"
find "$ROOT_DIR/code/baselines" "$ROOT_DIR/code/eviko_conv" \
  -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$SOURCE_TMP"
sha256sum "$ROOT_DIR/code/run_3dino_image_instance_ablation.sh" >> "$SOURCE_TMP"
if [[ -f "$SOURCE_MANIFEST" ]]; then
  if ! cmp -s "$SOURCE_MANIFEST" "$SOURCE_TMP"; then
    rm -f "$SOURCE_TMP"
    echo "Source manifest differs from existing queue: $SOURCE_MANIFEST" >&2
    exit 2
  fi
  rm -f "$SOURCE_TMP"
else
  mv "$SOURCE_TMP" "$SOURCE_MANIFEST"
fi
SOURCE_SHA256="$(sha256sum "$SOURCE_MANIFEST" | awk '{print $1}')"
CSV_SHA256="$(sha256sum "$CSV_PATH" | awk '{print $1}')"
DINO_SHA256="$(sha256sum "$PRETRAINED_PATH" | awk '{print $1}')"
export SOURCE_SHA256 CSV_SHA256 DINO_SHA256

DATASET_MANIFEST="$OUTPUT_ROOT/dataset_manifest.json"
DATASET_TMP="$(mktemp "$OUTPUT_ROOT/.dataset_manifest.json.XXXXXX")"
ROOT_DIR="$ROOT_DIR" CSV_PATH="$CSV_PATH" DATA_ROOT="$DATA_ROOT" \
  CSV_SHA256="$CSV_SHA256" "$PYTHON_BIN" - "$DATASET_TMP" <<'PY'
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

csv_path = Path(os.environ["CSV_PATH"])
data_root = Path(os.environ["DATA_ROOT"])
frame = pd.read_csv(csv_path)
splits = frame["subset"].astype(str).str.strip().str.lower()
counts = {name: int((splits == name).sum()) for name in ("train", "val", "test")}
missing = [str(path) for path in frame["mri_path"]
           if not (data_root / str(path)).is_file()]
if missing:
    raise SystemExit(f"dataset contains {len(missing)} missing MRI files; first={missing[:5]}")
first = frame.loc[splits == "train"].iloc[0]
sample_path = data_root / str(first["mri_path"])
with np.load(sample_path) as archive:
    volume = archive["data"]
    sample = {"relative_path": str(first["mri_path"]),
              "shape": list(volume.shape), "dtype": str(volume.dtype),
              "size_bytes": sample_path.stat().st_size}
result = {
    "csv_path": str(csv_path.resolve()),
    "csv_sha256": os.environ["CSV_SHA256"],
    "data_root": str(data_root.resolve()),
    "rows": int(len(frame)), "split_counts": counts,
    "missing_mri_count": 0, "sample_mri": sample,
}
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
PY
if [[ -f "$DATASET_MANIFEST" ]]; then
  if ! cmp -s "$DATASET_MANIFEST" "$DATASET_TMP"; then
    rm -f "$DATASET_TMP"
    echo "Dataset manifest differs from existing queue: $DATASET_MANIFEST" >&2
    exit 2
  fi
  rm -f "$DATASET_TMP"
else
  mv "$DATASET_TMP" "$DATASET_MANIFEST"
fi

COMMON_ARGS=(
  --csv_path "$CSV_PATH"
  --data_root "$DATA_ROOT"
  --data_pipeline ijepa_r1
  --pretrained_path "$PRETRAINED_PATH"
  --mode ordinal
  --epochs 30
  --train_bs 8
  --eval_bs 4
  --num_workers 4
  --lr 1e-4
  --max_lr 3e-4
  --pct_start 0.2
  --patience 10
  --min_epochs_before_early_stop 25
  --grad_clip 1
  --weight_decay 0
  --focal_gamma 1.2
  --loss focal
  --early_stop_metric accuracy
  --amp
  --seed 42
  --window 0
  --validation_selected_only
)

run_one() {
  local name="$1"
  shift
  local out_dir="$OUTPUT_ROOT/$name"
  if [[ -f "$out_dir/test_evaluation/test_metrics.json" ]]; then
    echo "[SKIP] completed artifact exists: $out_dir" >&2
    return 0
  fi
  if [[ -e "$out_dir" && "${ALLOW_EXISTING_OUTPUT:-0}" != "1" ]]; then
    echo "Refusing to reuse non-empty output directory: $out_dir" >&2
    echo "Set ALLOW_EXISTING_OUTPUT=1 only after checking its provenance." >&2
    return 2
  fi
  mkdir -p "$out_dir"
  local -a trainer_args=("${COMMON_ARGS[@]}" --out_dir "$out_dir" "$@")
  local run_manifest="$out_dir/run_manifest.json"
  export EVK_RUN_MANIFEST="$run_manifest"
  local args_json
  args_json="$("$PYTHON_BIN" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${trainer_args[@]}")"
  export EVK_RUN_NAME="$name" EVK_RUN_COMMAND_JSON="$args_json"

  {
    printf 'set -euo pipefail\n'
    printf 'cd %q\n' "$ROOT_DIR/code"
    printf 'export PYTHONPATH=%q\n' "$PYTHONPATH"
    printf 'export SOURCE_SHA256=%q CSV_SHA256=%q DINO_SHA256=%q\n' \
      "$SOURCE_SHA256" "$CSV_SHA256" "$DINO_SHA256"
    printf 'export EVK_RUN_MANIFEST=%q\n' "$run_manifest"
    printf '%q ' "$PYTHON_BIN" -u -m densetransformer_3dino.train "${trainer_args[@]}"
    printf '\n'
  } > "$out_dir/command.txt"
  "$PYTHON_BIN" - "$run_manifest" "$out_dir/command.txt" <<'PY'
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

out = Path(sys.argv[1])
command_path = Path(sys.argv[2])
dataset_path = Path(os.environ["OUTPUT_ROOT"]) / "dataset_manifest.json"
source_path = Path(os.environ["OUTPUT_ROOT"]) / "source.sha256"
smoke_path = Path(os.environ["OUTPUT_ROOT"]).parent / "startup_checks" / "image_instance_r1_current_path.txt"
smoke_dir = Path(smoke_path.read_text().strip()) if smoke_path.is_file() else None
admission_path = smoke_dir / "admission.json" if smoke_dir else None
device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
result = {
    "schema": 1,
    "run_name": os.environ["EVK_RUN_NAME"],
    "prepared_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "workspace": os.environ["ROOT_DIR"],
    "command": command_path.read_text(),
    "command_args": json.loads(os.environ["EVK_RUN_COMMAND_JSON"]),
    "source_manifest": str(source_path),
    "source_sha256": os.environ["SOURCE_SHA256"],
    "csv_sha256": os.environ["CSV_SHA256"],
    "pretrained_path": os.environ["PRETRAINED_PATH"],
    "pretrained_sha256": os.environ["DINO_SHA256"],
    "dataset_manifest": json.loads(dataset_path.read_text()),
    "admission_smoke": str(admission_path) if admission_path else None,
    "admission_smoke_sha256": __import__("hashlib").sha256(admission_path.read_bytes()).hexdigest()
        if admission_path and admission_path.is_file() else None,
    "environment": {
        "python": sys.executable, "python_version": platform.python_version(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "device": device,
        "device_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory
            if torch.cuda.is_available() else None,
        "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip()
            if Path("/sys/fs/cgroup/cpu.max").is_file() else None,
    },
}
out.write_text(json.dumps(result, indent=2, default=str) + "\n")
PY
  cp "$SOURCE_MANIFEST" "$out_dir/source.sha256"
  cp "$DATASET_MANIFEST" "$out_dir/dataset_manifest.json"
  cp "$run_manifest" "$out_dir/run_provenance.json"
  echo "[RUN] $name" >&2
  if "$PYTHON_BIN" -u -m densetransformer_3dino.train "${trainer_args[@]}"; then
    test -f "$out_dir/test_evaluation/test_metrics.json"
    printf '0\n' > "$out_dir/return_code.txt"
  else
    local rc=$?
    printf '%s\n' "$rc" > "$out_dir/return_code.txt"
    return "$rc"
  fi
}

# Family A: existing adapters/DenseBus plus the original vanilla DVPT path.
run_one 3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed42 \
  --adapter_mode v3_legacy_exact \
  --dense_mix concat \
  --prompt_mode dvpt \
  --num_prompts 50 \
  --instance_prompt_mode off

run_one 3dino_densebus_weightedsum_hybrid_dvpt_vanilla_r1_seed42 \
  --adapter_mode v3_legacy_exact \
  --dense_mix weighted_sum \
  --prompt_mode dvpt \
  --num_prompts 50 \
  --instance_prompt_mode off

# Common B2 settings for the no-adapter image-dominant family.
B2_ARGS=(
  --adapter_mode none
  --dense_mix concat
  --prompt_mode davpt
  --num_prompts 5
  --guided_prompts 5
  --use_prompt_ml
  --ml_beta 0.05
  --ml_lambda 0.05
  --ml_last_n 1
  --task_grad_to_prompt on
  --last_prompt_to_head off
  --prompt_head_mode cls
  --instance_prompt_mode image_dominant
)

run_one 3dino_no_adapter_davpt_b2_45inst_masked_sharedhead_r1_seed42 \
  "${B2_ARGS[@]}" --instance_prompt_count 45 --instance_prompt_mask on \
  --instance_prompt_head shared

run_one 3dino_no_adapter_davpt_b2_45inst_nomask_sharedhead_r1_seed42 \
  "${B2_ARGS[@]}" --instance_prompt_count 45 --instance_prompt_mask off \
  --instance_prompt_head shared

run_one 3dino_no_adapter_davpt_b2_45inst_masked_nohead_r1_seed42 \
  "${B2_ARGS[@]}" --instance_prompt_count 45 --instance_prompt_mask on \
  --instance_prompt_head cls

run_one 3dino_no_adapter_davpt_b2_45inst_nomask_nohead_r1_seed42 \
  "${B2_ARGS[@]}" --instance_prompt_count 45 --instance_prompt_mask off \
  --instance_prompt_head cls

run_one 3dino_no_adapter_davpt_b2_0inst_masked_reducedhead_r1_seed42 \
  "${B2_ARGS[@]}" --instance_prompt_count 0 --instance_prompt_mask on \
  --instance_prompt_head shared

run_one 3dino_no_adapter_davpt_b2_0inst_nomask_reducedhead_r1_seed42 \
  "${B2_ARGS[@]}" --instance_prompt_count 0 --instance_prompt_mask off \
  --instance_prompt_head shared

run_one 3dino_no_adapter_davpt_b2_0inst_masked_nohead_r1_seed42 \
  "${B2_ARGS[@]}" --instance_prompt_count 0 --instance_prompt_mask on \
  --instance_prompt_head cls

echo "[DONE] nine-run queue completed or skipped existing completed artifacts" >&2

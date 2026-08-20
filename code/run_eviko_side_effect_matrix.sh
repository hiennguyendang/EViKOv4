#!/usr/bin/env bash
# Reproducibility audit only.  This matrix deliberately has no dependency on the
# Phase-2 queue and writes only beneath its own audit directory.
set -u -o pipefail

ROOT=/network-volume/hungph-data/evk
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/eviko_side_effect_matrix_20260817"
PY=/network-volume/hungph-data/mri_venv/bin/python
SITE=/network-volume/hungph-data/evk_runtime/protocol_site
STRICT="$ROOT/code/strict_determinism_site"
CODE="$ROOT/code"
BASE="$CODE/baselines"
CSV=/network-volume/hungph-data/data/unified_xray_mri_label.csv
DATA=/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/
DINO=/network-volume/hungph-data/pretrained/3dino_vit_weights.pth
mkdir -p "$OUT"

# Freeze evidence of code/input/hardware at the exact start and end of the audit.
find "$CODE/eviko_conv" -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$OUT/source_at_start.sha256"
sha256sum "$CSV" "$DINO" > "$OUT/input_at_start.sha256"
{ date -u +'%FT%TZ'; nvidia-smi -q; } > "$OUT/gpu_at_start.txt" 2>&1 || true
PYTHONPATH="$SITE:$CODE:$BASE" "$PY" - <<'PY' > "$OUT/runtime_at_start.txt"
import numpy, torch, tqdm
print('torch=', torch.__version__, 'cuda=', torch.version.cuda)
print('numpy=', numpy.__version__, 'tqdm=', tqdm.__version__)
print('device=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
PY

common=(
  -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO"
  --csv_path "$CSV" --data_root "$DATA" --loss focal --epochs 30 --stop_after_epoch 1
  --train_bs 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42
  --early_stop_metric accuracy --dense_mode full --dense_mix weighted_sum --dp 16
  --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn
  --vpt_dualbus_fusion true_mix --vpt_base_mode no_base --vpt_mode context
  --vpt_generator pool --vpt_update base --prompt_head_mode cls --no_vpt_share_up
)

run_one() {
  local label=$1 strict=$2 workers=$3 amp=$4
  local run="$OUT/$label"; mkdir -p "$run"
  local -a envs=("PYTHONPATH=$SITE:$CODE:$BASE" "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python" "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False")
  if [[ "$strict" == 1 ]]; then envs+=("EVK_STRICT_DETERMINISM=1" "CUBLAS_WORKSPACE_CONFIG=:4096:8" "PYTHONPATH=$STRICT:$SITE:$CODE:$BASE"); fi
  local -a args=("${common[@]}" --out_dir "$run" --num_workers "$workers")
  [[ "$amp" == 1 ]] && args+=(--amp)
  printf '%q ' env "${envs[@]}" "$PY" "${args[@]}" > "$run/command.txt"; printf '\n' >> "$run/command.txt"
  env "${envs[@]}" "$PY" "${args[@]}" > "$run/training.stdout.log" 2>&1
  local status=$?
  printf '%s\n' "$status" > "$run/exit_status.txt"
  tr '\r' '\n' < "$run/training.stdout.log" | rg '^\[E1\] train loss ' | head -1 > "$run/e1_summary.txt"
  # Ordered content digests only: paths intentionally differ between _a/_b.
  find "$run" -maxdepth 1 -type f \( -name '*.pt' -o -name 'e1_summary.txt' \) -print0 | sort -z | xargs -0 -r sha256sum | awk '{print $1}' > "$run/artifacts.sha256"
  return "$status"
}

pair() {
  local name=$1 strict=$2 workers=$3 amp=$4
  run_one "${name}_a" "$strict" "$workers" "$amp" || true
  run_one "${name}_b" "$strict" "$workers" "$amp" || true
  if cmp "$OUT/${name}_a/e1_summary.txt" "$OUT/${name}_b/e1_summary.txt" && \
     cmp "$OUT/${name}_a/artifacts.sha256" "$OUT/${name}_b/artifacts.sha256"; then
    echo "PASS $name" | tee -a "$OUT/RESULTS.txt"
  else
    echo "FAIL $name" | tee -a "$OUT/RESULTS.txt"
  fi
}

# Existing G1 strict A/B is the strict+nw8+BF16 integration check.  These
# three pairs identify the remaining axes independently:
# - nw0 strict/BF16: CUDA+AMP+optimizer without multiprocessing workers.
# - nw8 non-strict/BF16: magnitude of ordinary operational variability.
# - nw0 strict/FP32: CUDA+optimizer without BF16 autocast.
pair strict_nw0_bf16 1 0 1
pair ordinary_nw8_bf16 0 8 1
pair strict_nw0_fp32 1 0 0

find "$CODE/eviko_conv" -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$OUT/source_at_end.sha256"
if cmp "$OUT/source_at_start.sha256" "$OUT/source_at_end.sha256"; then
  echo 'SOURCE_UNCHANGED' | tee -a "$OUT/RESULTS.txt"
else
  echo 'SOURCE_CHANGED_DURING_AUDIT' | tee -a "$OUT/RESULTS.txt"
fi
{ date -u +'%FT%TZ'; nvidia-smi -q; } > "$OUT/gpu_at_end.txt" 2>&1 || true

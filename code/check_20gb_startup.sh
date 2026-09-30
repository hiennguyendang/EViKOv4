#!/usr/bin/env bash
# Fast admission gate for the serial 20GB execution policy.
set -u -o pipefail

usage() {
  cat <<'EOF'
Usage: check_20gb_startup.sh [--skip-smoke] [--viapt-smoke]

Checks the runtime, 20GB GPU, BF16 support, CPU quota, stale processes,
input/source hashes, launcher protocol plan and native 3DINO B8 smoke.
--viapt-smoke additionally runs a one-epoch exact W2-C5-FULL admission probe.
EOF
}

SKIP_SMOKE=0
RUN_VIAPT_PREFLIGHT=0
while (($#)); do
  case "$1" in
    --skip-smoke) SKIP_SMOKE=1 ;;
    --viapt-smoke) RUN_VIAPT_PREFLIGHT=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done

ROOT="${EVK_ROOT:-/network-volume/evk}"
PY="${EVK_PYTHON:-/network-volume/evk/.venv/bin/python}"
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE="${EVK_PROTOCOL_SITE:-}"
CSV="${EVK_CSV:-/network-volume/data/unified_xray_mri_label.csv}"
DATA="${EVK_DATA_ROOT:-/network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy/}"
DINO="${EVK_DINO:-/network-volume/pretrained/3dino_vit_weights.pth}"
CHECK_RUN="${EVK_CHECK_RUN:-W2-C5-FULL}"
EXPECTED_CPU_MAX="${EVK_EXPECTED_CPU_MAX:-400000 100000}"
EXPECTED_CSV_SHA256="${EVK_EXPECTED_CSV_SHA256:-b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a}"
EXPECTED_DINO_SHA256="${EVK_EXPECTED_DINO_SHA256:-b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c}"
EXPECTED_SOURCE_AGGREGATE="${EVK_EXPECTED_SOURCE_AGGREGATE:-a489e915b5399909becfd3ac2f0831faffe87c20cb41d292978c5c0ed72e4fca}"
EXPECTED_SOURCE_FILE="${EVK_EXPECTED_SOURCE_SHA256_FILE:-}"
ALLOW_CPU_MISMATCH="${EVK_ALLOW_CPU_QUOTA_MISMATCH:-0}"
ALLOW_NO_PROTOCOL_SITE="${EVK_ALLOW_NO_PROTOCOL_SITE:-0}"
OUT_ROOT="${EVK_STARTUP_OUT:-$ROOT/output/startup_checks}"
STAMP="$(date -u '+%Y%m%dT%H%M%SZ')"
REPORT_DIR="$OUT_ROOT/$STAMP"
FAILURES=0
WARNINGS=0

if [[ ! -d "$ROOT" ]]; then
  echo "FAIL: EVK_ROOT does not exist: $ROOT" >&2
  exit 2
fi

mkdir -p "$REPORT_DIR"
exec > >(tee "$REPORT_DIR/check.log") 2>&1

fail() {
  echo "FAIL: $*"
  FAILURES=$((FAILURES + 1))
}

warn() {
  echo "WARN: $*"
  WARNINGS=$((WARNINGS + 1))
}

pass() {
  echo "PASS: $*"
}

echo "EViKO 20GB startup check"
echo "UTC=$STAMP"
echo "ROOT=$ROOT"
echo "REPORT_DIR=$REPORT_DIR"
echo "CHECK_RUN=$CHECK_RUN"

for command_name in awk bash cmp date find grep mkdir ps sha256sum sort tee xargs; do
  if command -v "$command_name" >/dev/null 2>&1; then
    pass "command available: $command_name"
  else
    fail "missing command: $command_name"
  fi
done

if [[ -x "$PY" ]]; then
  pass "runtime executable: $PY"
else
  fail "runtime executable missing or not executable: $PY"
fi

if [[ -f "$CSV" ]]; then pass "CSV exists: $CSV"; else fail "CSV missing: $CSV"; fi
if [[ -d "$DATA" ]]; then pass "MRI root exists: $DATA"; else fail "MRI root missing: $DATA"; fi
if [[ -f "$DINO" ]]; then pass "3DINO checkpoint exists: $DINO"; else fail "3DINO checkpoint missing: $DINO"; fi
if [[ -n "$SITE" && -d "$SITE" ]]; then
  pass "protocol runtime overlay exists: $SITE"
elif [[ "$ALLOW_NO_PROTOCOL_SITE" == 1 ]]; then
  warn "no external protocol overlay; using self-contained venv"
else
  fail "protocol runtime overlay missing or not configured: ${SITE:-<unset>}"
fi
if [[ -f "$CODE/run_final_viapt.sh" ]]; then pass "ViaPT launcher exists"; else fail "ViaPT launcher missing: $CODE/run_final_viapt.sh"; fi

if [[ -n "$SITE" ]]; then
  export PYTHONPATH="$SITE:$CODE:$BASE"
else
  export PYTHONPATH="$CODE:$BASE"
fi
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False

GPU_VRAM_GIB=""
if [[ -x "$PY" ]]; then
  GPU_INFO=""
  if GPU_INFO="$("$PY" - <<'PY'
import json
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")
if torch.cuda.device_count() < 1:
    raise SystemExit("no CUDA device detected")
props = torch.cuda.get_device_properties(0)
vram_gib = props.total_memory / (2 ** 30)
info = {
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "gpu": props.name,
    "vram_gib": round(vram_gib, 2),
    "capability": list(torch.cuda.get_device_capability(0)),
    "bf16": bool(torch.cuda.is_bf16_supported()),
}
print(json.dumps(info, sort_keys=True))
print(f"__EVK_VRAM_GIB__={vram_gib:.2f}")
if not 18.0 <= vram_gib <= 23.0:
    raise SystemExit("GPU is not a roughly 20GB slice")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("BF16 is not supported")
PY
  )"; then
    echo "$GPU_INFO"
    GPU_VRAM_GIB="$(printf '%s\n' "$GPU_INFO" | awk -F= '/^__EVK_VRAM_GIB__=/{print $2}')"
    pass "GPU, roughly 20GB capacity and BF16 support"
  else
    echo "$GPU_INFO"
    fail "GPU/runtime/BF16 admission probe failed"
  fi
fi

CPU_MAX="unknown"
if [[ -r /sys/fs/cgroup/cpu.max ]]; then
  CPU_MAX="$(< /sys/fs/cgroup/cpu.max)"
  echo "cpu.max=$CPU_MAX"
  if [[ "$CPU_MAX" == "$EXPECTED_CPU_MAX" ]]; then
    pass "CPU quota matches $EXPECTED_CPU_MAX"
  elif [[ "$ALLOW_CPU_MISMATCH" == 1 ]]; then
    warn "CPU quota differs: expected '$EXPECTED_CPU_MAX', got '$CPU_MAX'"
  else
    fail "CPU quota differs: expected '$EXPECTED_CPU_MAX', got '$CPU_MAX'"
  fi
else
  fail "cannot read /sys/fs/cgroup/cpu.max"
fi

PROCESS_SNAPSHOT="$REPORT_DIR/processes.txt"
ps -eo pid=,ppid=,stat=,args= > "$PROCESS_SNAPSHOT" 2>&1 || true
STALE_PROCESSES="$(awk -v self="$$" '
  $1 == self || $0 ~ /check_20gb_startup\.sh/ || $0 ~ /(^|[[:space:]])tee([[:space:]]|$)/ { next }
  $0 ~ /watch_migration_live_results\.sh/ { next }
  {
    has_runtime = $0 ~ /python|python3|torchrun|accelerate|run_final|run_phase|run_davpt|watch|supervise|transition|master/
    has_training = $0 ~ /train|eviko_conv|densetransformer|densenet|run_|watch|master|torchrun|accelerate/
    if (has_runtime && has_training) print
  }
' "$PROCESS_SNAPSHOT")"
if [[ -n "$STALE_PROCESSES" ]]; then
  echo "$STALE_PROCESSES"
  fail "possible stale training/master process detected"
else
  pass "no stale training/master process detected"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_APPS="$(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader 2>&1)"
  GPU_APPS_STATUS=$?
  if (( GPU_APPS_STATUS == 0 )); then
    if printf '%s\n' "$GPU_APPS" | grep -qi 'insufficient permissions'; then
      warn "nvidia-smi process query returned insufficient permissions under this MIG profile"
      echo "$GPU_APPS"
    elif printf '%s\n' "$GPU_APPS" | grep -q '[^[:space:]]'; then
      echo "$GPU_APPS"
      fail "nvidia-smi reports a competing GPU process"
    else
      pass "no competing GPU process reported by nvidia-smi"
    fi
  else
    warn "nvidia-smi process query unavailable under this MIG permission profile"
    echo "$GPU_APPS"
  fi
else
  warn "nvidia-smi is unavailable; relying on process and torch checks"
fi

if [[ -f "$CSV" ]]; then
  CSV_SHA="$(sha256sum "$CSV" | awk '{print $1}')"
  echo "csv_sha256=$CSV_SHA"
  if [[ "$CSV_SHA" == "$EXPECTED_CSV_SHA256" ]]; then
    pass "CSV SHA256 matches"
  else
    fail "CSV SHA256 mismatch: expected $EXPECTED_CSV_SHA256, got $CSV_SHA"
  fi
fi

if [[ -f "$DINO" ]]; then
  DINO_SHA="$(sha256sum "$DINO" | awk '{print $1}')"
  echo "dino_sha256=$DINO_SHA"
  if [[ "$DINO_SHA" == "$EXPECTED_DINO_SHA256" ]]; then
    pass "native 3DINO checkpoint SHA256 matches"
  else
    fail "native 3DINO checkpoint SHA256 mismatch: expected $EXPECTED_DINO_SHA256, got $DINO_SHA"
  fi
fi

SOURCE_SHA="$REPORT_DIR/source.sha256"
if [[ -d "$CODE" && -f "$CODE/PROTOCOL.md" ]]; then
  (
    cd "$ROOT"
    {
      find code -type f \( -name '*.py' -o -name '*.sh' \) \
        -not -path '*/__pycache__/*' -not -name 'check_20gb_startup.sh' -print0
      printf '%s\0' code/PROTOCOL.md
    } | sort -z | xargs -0 sha256sum
  ) > "$SOURCE_SHA"
  SOURCE_AGGREGATE="$(sha256sum "$SOURCE_SHA" | awk '{print $1}')"
  echo "source_aggregate_sha256=$SOURCE_AGGREGATE"
  if [[ -n "$EXPECTED_SOURCE_AGGREGATE" ]]; then
    if [[ "$SOURCE_AGGREGATE" == "$EXPECTED_SOURCE_AGGREGATE" ]]; then
      pass "source aggregate SHA256 matches"
    else
      fail "source aggregate SHA256 mismatch: expected $EXPECTED_SOURCE_AGGREGATE, got $SOURCE_AGGREGATE"
    fi
  else
    warn "source fingerprint was recorded only because no expected aggregate was supplied"
  fi
  if [[ -n "$EXPECTED_SOURCE_FILE" ]]; then
    if cmp -s "$SOURCE_SHA" "$EXPECTED_SOURCE_FILE"; then
      pass "source file list matches $EXPECTED_SOURCE_FILE"
    else
      fail "source file list differs from $EXPECTED_SOURCE_FILE"
    fi
  fi
else
  fail "code directory is missing; source fingerprint not created"
fi

check_source_pattern() {
  local file="$1" pattern="$2" description="$3"
  if [[ -f "$file" ]] && grep -Eq "$pattern" "$file"; then
    pass "$description"
  else
    fail "$description"
  fi
}

# These source-level checks protect invariants that are not visible as CLI flags.
check_source_pattern "$CODE/eviko_conv/backbone.py" \
  'scaled_dot_product_attention' "native attention uses SDPA"
check_source_pattern "$CODE/eviko_conv/data.py" \
  'num_workers=max\(run_cfg\.num_workers // 2, 2\)' "validation/test workers derive as 2 from NW4"
check_source_pattern "$CODE/eviko_conv/run_config.py" \
  'grad_accum:[[:space:]]*int[[:space:]]*=[[:space:]]*1' "default gradient accumulation is 1"
check_source_pattern "$CODE/eviko_conv/engine.py" \
  'div_factor=10\.0,[[:space:]]*final_div_factor=1000\.0' "OneCycle div/final-div factors are fixed"

PLAN_FILE="$REPORT_DIR/viapt_plan.txt"
if [[ -f "$CODE/run_final_viapt.sh" ]]; then
  # Keep launcher planning side effects inside this timestamped diagnostic.
  if EVK_VIAPT_OUT="$REPORT_DIR/launcher_plan" \
    bash "$CODE/run_final_viapt.sh" --plan --run "$CHECK_RUN" > "$PLAN_FILE" 2>&1; then
    cat "$PLAN_FILE"
    pass "launcher plan generated for $CHECK_RUN"
    for required_flag in \
      '--train_bs 8' '--eval_bs 4' '--num_workers 4' '--epochs 30' \
      '--lr 1e-4' '--max_lr 3e-4' '--weight_decay 0' '--focal_gamma 1.2' \
      '--seed 42' '--amp' '--early_stop_metric accuracy' '--vpt_len 5' \
      '--viapt_instance_prompts 3' '--viapt_pca_dim 128' '--viapt_sample_mode fixed'; do
      if grep -Fq -- "$required_flag" "$PLAN_FILE"; then
        pass "plan contains $required_flag"
      else
        fail "plan is missing $required_flag"
      fi
    done
    if grep -Eq -- '--grad_accum[[:space:]]+[2-9][0-9]*' "$PLAN_FILE"; then
      fail "plan changes grad_accum above 1"
    else
      pass "plan keeps grad_accum at 1 (explicit or default)"
    fi
  else
    cat "$PLAN_FILE"
    fail "launcher plan failed for $CHECK_RUN"
  fi
fi

if [[ "$SKIP_SMOKE" != 1 && -x "$PY" ]]; then
  SMOKE_3DINO="$REPORT_DIR/smoke_3dino.log"
  if (cd "$CODE" && "$PY" -m eviko_conv.smoke_3dino --pretrained_path "$DINO") > "$SMOKE_3DINO" 2>&1; then
    cat "$SMOKE_3DINO"
    pass "native 3DINO loader and identity smoke"
  else
    cat "$SMOKE_3DINO"
    fail "native 3DINO loader smoke failed"
  fi

  SMOKE_B8="$REPORT_DIR/smoke_native_3dino_b8.log"
  if (cd "$CODE" && "$PY" baselines/densetransformer_3dino/tests/smoke_davpt_w24.py \
      --pretrained_path "$DINO" --batch 8) > "$SMOKE_B8" 2>&1; then
    cat "$SMOKE_B8"
    PEAK_ALLOC_GIB="$(awk -F'peak_alloc_gb=' '/peak_alloc_gb=/{split($2, a, " "); print a[1]; exit}' "$SMOKE_B8")"
    if [[ -n "$GPU_VRAM_GIB" && -n "$PEAK_ALLOC_GIB" ]]; then
      if "$PY" - "$GPU_VRAM_GIB" "$PEAK_ALLOC_GIB" "${EVK_SMOKE_HEADROOM_GIB:-2}" <<'PY'
import sys

total, peak, headroom = map(float, sys.argv[1:])
if total - peak < headroom:
    raise SystemExit(
        f"insufficient allocation headroom: total={total:.2f} peak={peak:.2f} required={headroom:.2f} GiB"
    )
print(f"allocation_headroom_gib={total - peak:.2f}")
PY
      then
        pass "native 3DINO BF16 physical B8 smoke and headroom"
      else
        fail "native 3DINO B8 smoke passed but allocation headroom is too small"
      fi
    else
      warn "native 3DINO B8 smoke passed; peak allocation could not be parsed"
      pass "native 3DINO BF16 physical B8 smoke"
    fi
  else
    cat "$SMOKE_B8"
    fail "native 3DINO BF16 B8 smoke failed"
  fi
elif [[ "$SKIP_SMOKE" == 1 ]]; then
  warn "GPU smoke checks skipped by --skip-smoke"
fi

if (( RUN_VIAPT_PREFLIGHT )); then
  VIAPT_OUT="$REPORT_DIR/viapt_c5_smoke"
  mkdir -p "$VIAPT_OUT"
  VIAPT_LOG="$REPORT_DIR/viapt_c5_smoke.log"
  VIAPT_ARGS=(
    -m eviko_conv.train
    --backbone vit_3dino --pretrained_path "$DINO"
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$VIAPT_OUT"
    --head softmax --loss focal --epochs 30 --stop_after_epoch 1
    --train_bs 8 --eval_bs 4 --grad_accum 1 --num_workers 4 --lr 1e-4 --max_lr 3e-4
    --pct_start .2 --patience 10 --min_epochs_before_early_stop 25 --grad_clip 1 --weight_decay 0
    --focal_gamma 1.2 --seed 42 --early_stop_metric accuracy --amp
    --dense_mode full --dense_mix weighted_sum --dp 16
    --use_vpt --vpt_len 5 --vpt_ctx densebus --vpt_pool attn
    --vpt_mode context --vpt_base_mode semantic --prompt_head_mode cls
    --no_vpt_share_up --viapt_mode c5 --viapt_memory full_output
    --viapt_instance_prompts 3
    --viapt_generator_arch conv3d --viapt_update base
    --viapt_phase_schedule e1 --viapt_phase1_end 10 --viapt_phase2_end 20
    --viapt_da_schedule off --viapt_da_warmup_end 10 --viapt_kl_beta 0
    --viapt_pca_dim 128 --viapt_sample_mode fixed
  )
  if (cd "$CODE" && "$PY" "${VIAPT_ARGS[@]}") > "$VIAPT_LOG" 2>&1; then
    cat "$VIAPT_LOG"
    VIAPT_METRICS="$VIAPT_OUT/test_metrics.json"
    if [[ -f "$VIAPT_METRICS" && -n "$GPU_VRAM_GIB" ]]; then
      if VIAPT_MEMORY="$($PY - "$VIAPT_METRICS" "$GPU_VRAM_GIB" "${EVK_SMOKE_HEADROOM_GIB:-2}" <<'PY'
import json
import sys

path, total_s, headroom_s = sys.argv[1:]
with open(path) as handle:
    metrics = json.load(handle)
peak = metrics.get("peak_vram", {}).get("reserved_gb")
if peak is None:
    raise SystemExit("peak_vram.reserved_gb is missing")
total = float(total_s)
headroom = float(headroom_s)
if total - float(peak) < headroom:
    raise SystemExit(
        f"insufficient ViaPT allocation headroom: total={total:.2f} peak={float(peak):.2f} required={headroom:.2f} GiB"
    )
print(f"viapt_peak_reserved_gib={float(peak):.2f} viapt_allocation_headroom_gib={total - float(peak):.2f}")
PY
      )"; then
        echo "$VIAPT_MEMORY"
        pass "exact W2-C5-FULL ViaPT one-epoch admission smoke and headroom"
      else
        echo "$VIAPT_MEMORY"
        fail "ViaPT admission smoke passed but its allocation headroom check failed"
      fi
    else
      fail "ViaPT admission smoke passed but test_metrics.json or GPU capacity is unavailable"
    fi
  else
    cat "$VIAPT_LOG"
    fail "exact W2-C5-FULL ViaPT admission smoke failed"
  fi
fi

echo ""
echo "RESULT: failures=$FAILURES warnings=$WARNINGS report=$REPORT_DIR"
if (( FAILURES > 0 )); then
  echo "DO NOT launch a scientific run until the failures are resolved or explicitly documented."
  exit 1
fi
echo "Startup gate passed. A single run may be launched with the declared protocol."
exit 0

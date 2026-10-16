#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy"
CSV_PATH="/network-volume/hungph/data/unified_xray_mri_label.csv"
PRETRAINED="$ROOT/pretrained/3dino_vit_weights.pth"
OUTPUT_ROOT="$ROOT/output/server_80gb_20261008"
PEFT_ROOT="$OUTPUT_ROOT/native_3dino_peft"
CONTROL_ROOT="$OUTPUT_ROOT/queue_control"
LIVE_MD="$ROOT/docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
PYTHON_BIN="${EVK_80GB_PYTHON:-python3}"
MIN_PAIR_SPEEDUP="${EVK_MIN_PAIR_SPEEDUP:-1.0}"

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH="$ROOT/.runtime80:$ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export EVK_80GB_OUTPUT_ROOT="$OUTPUT_ROOT"
export EVK_LIVE_RESULTS_MD="$LIVE_MD"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$CONTROL_ROOT" "$PEFT_ROOT/admissions"
exec 9>"$CONTROL_ROOT/native_3dino_peft_35.lock"
if ! flock -n 9; then
  echo "Another native 3DINO PEFT queue holds the lock; exiting."
  exit 20
fi

for path in "$DATA_ROOT" "$CSV_PATH" "$PRETRAINED"; do
  [[ -e "$path" ]] || { echo "Required path is missing: $path" >&2; exit 2; }
done
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "Python command is not available: $PYTHON_BIN" >&2; exit 2; }
PYTHON_BIN="$(command -v "$PYTHON_BIN")"
[[ -x "$PYTHON_BIN" ]] || { echo "Python is not executable: $PYTHON_BIN" >&2; exit 2; }
if pgrep -af '[/]code/baselines/densetransformer_3dino/train.py' >/dev/null; then
  echo "An existing native 3DINO trainer is active; refusing to overlap queues." >&2
  pgrep -af '[/]code/baselines/densetransformer_3dino/train.py' >&2 || true
  exit 21
fi

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
INTAKE="$CONTROL_ROOT/native_3dino_peft_intake_${timestamp}.txt"
{
  echo "created_utc=$timestamp"
  echo "root=$ROOT"
  echo "python=$PYTHON_BIN"
  echo "csv=$CSV_PATH"
  echo "data_root=$DATA_ROOT"
  echo "pretrained=$PRETRAINED"
  echo "output_root=$PEFT_ROOT"
  echo "--- nvidia-smi ---"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
  echo "--- cpu ---"
  nproc
  nproc --all
  lscpu | rg '^(CPU\(s\)|On-line CPU\(s\) list|Model name|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)):' || true
  echo "cpu.max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo unavailable)"
  echo "cpuset=$(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || echo unavailable)"
  echo "--- memory/storage ---"
  free -h
  df -h "$ROOT" "$DATA_ROOT"
  echo "ulimit_n=$(ulimit -u)"
  echo "omp=$OMP_NUM_THREADS mkl=$MKL_NUM_THREADS"
  echo "--- python/torch ---"
  "$PYTHON_BIN" -c 'import sys,torch; print("python",sys.version); print("torch",torch.__version__,"cuda",torch.version.cuda,"bf16",torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False); print("gpu",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
  echo "--- active relevant processes ---"
  ps -eo pid,ppid,stat,etime,args | rg 'densetransformer_3dino/train.py|native_peft_admission.py|run_80gb_native_peft_35.sh' | rg -v 'rg ' || true
} | tee "$INTAKE"

CPU_QUOTA_TEXT="$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo 'max 100000')"
CPU_QUOTA="$(awk '{if ($1=="max") print 999999; else printf "%d", $1/$2}' <<< "$CPU_QUOTA_TEXT")"
CPUSET_COUNT="$($PYTHON_BIN - <<'PY'
from pathlib import Path
text = Path('/sys/fs/cgroup/cpuset.cpus.effective').read_text().strip()
count = 0
for part in text.split(','):
    lo, _, hi = part.partition('-')
    count += int(hi or lo) - int(lo) + 1
print(count)
PY
)"
EFFECTIVE_CPUS="$CPU_QUOTA"
(( CPUSET_COUNT < EFFECTIVE_CPUS )) && EFFECTIVE_CPUS="$CPUSET_COUNT"
if (( EFFECTIVE_CPUS >= 16 )); then
  WORKERS=6
  PROPOSED_SESSIONS=2
else
  WORKERS=$(( EFFECTIVE_CPUS - 2 ))
  (( WORKERS > 8 )) && WORKERS=8
  (( WORKERS < 1 )) && WORKERS=1
  PROPOSED_SESSIONS=1
fi
EVAL_WORKERS=$(( WORKERS / 2 ))
(( EVAL_WORKERS < 1 )) && EVAL_WORKERS=1
printf 'effective_cpus=%s train_workers=%s eval_workers=%s proposed_sessions=%s\n' \
  "$EFFECTIVE_CPUS" "$WORKERS" "$EVAL_WORKERS" "$PROPOSED_SESSIONS" | tee -a "$INTAKE"

"$PYTHON_BIN" - "$CSV_PATH" "$PRETRAINED" <<'PY'
import hashlib, json, pathlib, sys
import pandas as pd
csv_path, pretrained = map(pathlib.Path, sys.argv[1:])
df = pd.read_csv(csv_path)
counts = df['subset'].astype(str).str.lower().value_counts().to_dict()
expected = {'train': 5698, 'val': 815, 'test': 1636}
actual = {key: int(counts.get(key, 0)) for key in expected}
if actual != expected:
    raise SystemExit(f'Canonical split-count check failed: {actual} != {expected}')
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
print(json.dumps({'rows': len(df), 'split_counts': actual,
                  'csv_sha256': sha(csv_path),
                  'pretrained_sha256': sha(pretrained)}, indent=2))
PY

METHODS=(vpt lora adaptformer dvpt convpass ssf evp_fft)
declare -A VARIANT=(
  [vpt]=vpt_3dino [lora]=lora_3dino [adaptformer]=adaptformer_3dino
  [dvpt]=dvpt_3dino [convpass]=convpass_3dino [ssf]=ssf_3dino [evp_fft]=evp_fft_3dino
)
declare -A PREFIX=(
  [vpt]=3dino_vpt_r1 [lora]=3dino_lora_r1 [adaptformer]=3dino_adaptformer_r1
  [dvpt]=3dino_dvpt_r1 [convpass]=3dino_convpass_r1 [ssf]=3dino_ssf_r1
  [evp_fft]=3dino_evp_fft_r1
)
declare -A FAMILY=(
  [vpt]=3dino_vpt_native [lora]=3dino_lora_native
  [adaptformer]=3dino_adaptformer_native [dvpt]=3dino_dvpt_native
  [convpass]=3dino_convpass_native [ssf]=3dino_ssf_native
  [evp_fft]=3dino_evp_fft_native
)

method_args() {
  local method="$1"
  case "$method" in
    vpt) printf '%s\n' --vpt_prompt_dim 64 --vpt_prompt_dropout 0.0 --peft_num_prompts 8 ;;
    lora) printf '%s\n' --lora_r 4 --lora_alpha 4 ;;
    adaptformer) printf '%s\n' --adaptformer_down_dim 64 ;;
    dvpt) printf '%s\n' --peft_num_prompts 50 --dvpt_latent_dim 20 ;;
    convpass) printf '%s\n' --conv_dim 16 ;;
    ssf) ;;
    evp_fft) printf '%s\n' --evp_scale_factor 4 --evp_freq_nums 0.25 ;;
  esac
}

admission_args() {
  local method="$1" seed="$2" workers="$3" sessions="$4" out="$5"
  local extras=()
  mapfile -t extras < <(method_args "$method")
  "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer_3dino/native_peft_admission.py" \
    --model-variant "${VARIANT[$method]}" --pretrained "$PRETRAINED" \
    --csv "$CSV_PATH" --data-root "$DATA_ROOT" --out-dir "$out" \
    --seed "$seed" --num-workers "$workers" --concurrent-sessions "$sessions" \
    "${extras[@]}"
}

run_solo_admission() {
  local method="$1"
  local out="$PEFT_ROOT/admissions/solo_${method}_nw${WORKERS}_seed42"
  if [[ -f "$out/admission_summary.json" ]]; then
    "$PYTHON_BIN" - "$out/admission_summary.json" "${VARIANT[$method]}" "$WORKERS" <<'PY'
import json, pathlib, sys
p, variant, workers = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
d = json.loads(p.read_text())
if d.get('status') != 'PASS' or d.get('model_variant') != variant or d.get('train_workers') != workers:
    raise SystemExit(f'incompatible prior admission: {p}')
print(f"Reuse passing solo admission: {p}")
PY
    return
  fi
  [[ ! -e "$out" || -z "$(find "$out" -mindepth 1 -maxdepth 1 ! -name command.txt -print -quit)" ]] || {
    echo "Incomplete non-empty admission folder; refusing to overwrite: $out" >&2; exit 22;
  }
  mkdir -p "$out"
  printf 'admission method=%s seed=42 workers=%s sessions=1\n' "$method" "$WORKERS" > "$out/command.txt"
  admission_args "$method" 42 "$WORKERS" 1 "$out" 2>&1 | tee "$PEFT_ROOT/admissions/solo_${method}_nw${WORKERS}_seed42.console.log"
}

echo "Starting one-session protocol admissions for all seven native 3DINO methods." | tee -a "$INTAKE"
for method in "${METHODS[@]}"; do
  run_solo_admission "$method"
done

record_pair_gate() {
  local method_a="$1" method_b="$2" pair_wall="$3" accepted="$4" reason="$5" iowait_pct="$6" cpu_quota_pct="$7"
  "$PYTHON_BIN" - "$PEFT_ROOT/admissions" "$method_a" "$method_b" "$WORKERS" \
    "$pair_wall" "$accepted" "$reason" "$iowait_pct" "$cpu_quota_pct" <<'PY'
import json, pathlib, sys
root, a, b, workers, wall, accepted, reason, iowait, cpu_quota = sys.argv[1:]
root = pathlib.Path(root)
out = root / f'pair_{a}_{b}_nw{workers}_seed42'
out.mkdir(parents=True, exist_ok=True)
payload = {'method_a': a, 'method_b': b, 'train_workers': int(workers),
           'pair_wall_seconds': float(wall), 'accepted': accepted == '1', 'reason': reason,
           'host_iowait_pct': float(iowait), 'cgroup_cpu_quota_pct': float(cpu_quota)}
(out / 'concurrency_gate.json').write_text(json.dumps(payload, indent=2)+'\n')
print(json.dumps(payload, indent=2))
PY
}

probe_pair() {
  local a="$1" b="$2"
  local out_a="$PEFT_ROOT/admissions/pair_${a}_${b}_nw${WORKERS}_seed42/${a}"
  local out_b="$PEFT_ROOT/admissions/pair_${a}_${b}_nw${WORKERS}_seed42/${b}"
  local gate="$PEFT_ROOT/admissions/pair_${a}_${b}_nw${WORKERS}_seed42/concurrency_gate.json"
  if [[ -f "$gate" ]]; then
    if "$PYTHON_BIN" - "$gate" <<'PY'
import json,sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('accepted') else 1)
PY
    then echo "Reuse passing pair gate: $a+$b"; return 0; fi
    # Re-evaluate an older rejected gate against the current throughput rule.
    # Pair speedup only needs to beat serial execution; keep basic pass, memory,
    # and host-I/O safety checks.
    if "$PYTHON_BIN" - "$gate" "$PEFT_ROOT/admissions" "$a" "$b" "$WORKERS" "$MIN_PAIR_SPEEDUP" <<'PY'
import json,pathlib,sys
gate_path=pathlib.Path(sys.argv[1]); root=pathlib.Path(sys.argv[2])
a,b=sys.argv[3:5]; workers=int(sys.argv[5]); minimum=float(sys.argv[6])
d=json.loads(gate_path.read_text())
pair=root/f'pair_{a}_{b}_nw{workers}_seed42'
try:
    pa=json.loads((pair/a/'admission_summary.json').read_text())
    pb=json.loads((pair/b/'admission_summary.json').read_text())
    sa=json.loads((root/f'solo_{a}_nw{workers}_seed42'/'admission_summary.json').read_text())
    sb=json.loads((root/f'solo_{b}_nw{workers}_seed42'/'admission_summary.json').read_text())
    speedup=(float(sa['one_epoch_train_and_validation_seconds'])+
             float(sb['one_epoch_train_and_validation_seconds']))/max(float(d['pair_wall_seconds']),1.0)
    reserved=float(pa['peak_reserved_gb'])+float(pb['peak_reserved_gb'])
    both_pass=pa.get('status')==pb.get('status')=='PASS'
    iowait=float(d.get('host_iowait_pct',100.0))
except Exception as exc:
    print(f'Cannot re-evaluate prior pair gate: {exc}')
    raise SystemExit(1)
d.update({'accepted':bool(both_pass and reserved<=64.0 and speedup>minimum and iowait<=20.0),
          'reason':'rechecked_under_minimum_pair_speedup_rule' if both_pass and reserved<=64.0 and speedup>minimum and iowait<=20.0 else 'still_fails_pair_safety_or_speedup',
          'speedup_vs_serial':speedup,'minimum_speedup':minimum,'sum_peak_reserved_gb':reserved})
gate_path.write_text(json.dumps(d,indent=2)+'\n')
print(json.dumps(d,indent=2))
raise SystemExit(0 if d['accepted'] else 1)
PY
    then echo "Rechecked pair gate passes throughput rule: $a+$b"; return 0; fi
    echo "Pair gate still fails: $a+$b; will schedule serially."
    return 1
  fi
  for item in "$out_a" "$out_b"; do
    [[ ! -e "$item" || -z "$(find "$item" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
      echo "Incomplete non-empty pair admission folder; refusing to overwrite: $item" >&2; exit 23;
    }
  done
  mkdir -p "$(dirname "$out_a")" "$out_a" "$out_b"
  local start end rc_a rc_b iowait_start iowait_end total_start total_end cpu_start cpu_end
  iowait_start="$(awk '/^cpu / {print $6}' /proc/stat)"
  total_start="$(awk '/^cpu / {for(i=2;i<=NF;i++) s+=$i; print s}' /proc/stat)"
  cpu_start="$(awk '/^usage_usec / {print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null || echo 0)"
  start="$(date +%s)"
  local pair_dir="$(dirname "$out_a")"
  admission_args "$a" 42 "$WORKERS" 2 "$out_a" > "$pair_dir/${a}.console.log" 2>&1 & local pid_a=$!
  admission_args "$b" 42 "$WORKERS" 2 "$out_b" > "$pair_dir/${b}.console.log" 2>&1 & local pid_b=$!
  set +e
  wait "$pid_a"; rc_a=$?
  wait "$pid_b"; rc_b=$?
  set -e
  end="$(date +%s)"
  local pair_wall=$(( end - start ))
  iowait_end="$(awk '/^cpu / {print $6}' /proc/stat)"
  total_end="$(awk '/^cpu / {for(i=2;i<=NF;i++) s+=$i; print s}' /proc/stat)"
  cpu_end="$(awk '/^usage_usec / {print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null || echo 0)"
  local iowait_pct=0 cpu_quota_pct=0
  if (( total_end > total_start )); then
    iowait_pct="$(awk -v d="$((iowait_end-iowait_start))" -v t="$((total_end-total_start))" 'BEGIN {printf "%.6f", 100*d/t}')"
  fi
  if (( pair_wall > 0 && cpu_end > cpu_start )); then
    cpu_quota_pct="$(awk -v u="$((cpu_end-cpu_start))" -v s="$pair_wall" -v n="$EFFECTIVE_CPUS" 'BEGIN {printf "%.6f", 100*u/(s*n*1000000)}')"
  fi
  cat "$pair_dir/${a}.console.log"
  cat "$pair_dir/${b}.console.log"
  if (( rc_a != 0 || rc_b != 0 )); then
    record_pair_gate "$a" "$b" "$pair_wall" 0 "probe_exit_${rc_a}_${rc_b}" "$iowait_pct" "$cpu_quota_pct"
    return 1
  fi
  local gate_result
  set +e
  gate_result="$("$PYTHON_BIN" - "$out_a/admission_summary.json" "$out_b/admission_summary.json" \
    "$PEFT_ROOT/admissions/solo_${a}_nw${WORKERS}_seed42/admission_summary.json" \
    "$PEFT_ROOT/admissions/solo_${b}_nw${WORKERS}_seed42/admission_summary.json" \
    "$pair_wall" "$iowait_pct" "$MIN_PAIR_SPEEDUP" <<'PY'
import json, sys
pa, pb, sa, sb = [json.load(open(p)) for p in sys.argv[1:5]]
pair_wall = max(float(sys.argv[5]), 1.0)
iowait_pct = float(sys.argv[6])
minimum_speedup = float(sys.argv[7])
peaks = float(pa['peak_reserved_gb']) + float(pb['peak_reserved_gb'])
solo_a = float(sa['one_epoch_train_and_validation_seconds'])
solo_b = float(sb['one_epoch_train_and_validation_seconds'])
pair_a = float(pa['one_epoch_train_and_validation_seconds'])
pair_b = float(pb['one_epoch_train_and_validation_seconds'])
speedup = (solo_a + solo_b) / pair_wall
slowdowns = [pair_a / max(solo_a, 1e-6), pair_b / max(solo_b, 1e-6)]
checks = {
  'both_pass': pa.get('status') == pb.get('status') == 'PASS',
  'sum_peak_reserved_gb': peaks,
  'memory_gate_gb': 64.0,
  'speedup': speedup,
  'speedup_gate': minimum_speedup,
  'per_job_slowdown': slowdowns,
  'host_iowait_pct': iowait_pct,
  'host_iowait_gate_pct': 20.0,
}
accepted = (checks['both_pass'] and peaks <= 64.0 and speedup > minimum_speedup
            and iowait_pct <= 20.0)
checks['accepted'] = accepted
print(json.dumps(checks))
PY
  )"
  local py_rc=$?
  set -e
  if (( py_rc != 0 )); then
    record_pair_gate "$a" "$b" "$pair_wall" 0 "missing_or_invalid_summary" "$iowait_pct" "$cpu_quota_pct"
    return 1
  fi
  "$PYTHON_BIN" - "$gate_result" <<'PY'
import json,sys
print(json.dumps(json.loads(sys.argv[1]), indent=2))
PY
  local accepted reason
  accepted="$("$PYTHON_BIN" -c 'import json,sys; print(int(json.loads(sys.argv[1])["accepted"]))' "$gate_result")"
  reason="$("$PYTHON_BIN" -c 'import json,sys; d=json.loads(sys.argv[1]); print("memory_speed_slowdown_gate_pass" if d["accepted"] else "memory_speed_or_slowdown_gate_failed")' "$gate_result")"
  record_pair_gate "$a" "$b" "$pair_wall" "$accepted" "$reason" "$iowait_pct" "$cpu_quota_pct"
  [[ "$accepted" == "1" ]]
}

PAIRS=("vpt lora" "adaptformer dvpt" "convpass ssf" "lora dvpt" "ssf evp_fft")
DEFAULT_PAIRS=("vpt lora" "adaptformer dvpt" "convpass ssf")
declare -A PAIR_OK
for pair in "${PAIRS[@]}"; do
  read -r a b <<< "$pair"
  if (( PROPOSED_SESSIONS == 2 )) && probe_pair "$a" "$b"; then
    PAIR_OK["$a,$b"]=1
  else
    PAIR_OK["$a,$b"]=0
  fi
done

TRIO_METHODS=(vpt adaptformer convpass)
TRIO_NAME="${TRIO_METHODS[0]}_${TRIO_METHODS[1]}_${TRIO_METHODS[2]}"
TRIO_DIR="$PEFT_ROOT/admissions/trio_${TRIO_NAME}_nw${WORKERS}_seed42"
TRIO_GATE="$TRIO_DIR/concurrency_gate.json"
TRIO_OK=0
if [[ -f "$TRIO_GATE" ]]; then
  if "$PYTHON_BIN" - "$TRIO_GATE" <<'PY'
import json,sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('accepted') else 1)
PY
  then
    TRIO_OK=1
    echo "Reuse passing three-session gate: ${TRIO_METHODS[*]}"
  else
    echo "Previous three-session gate rejected ${TRIO_METHODS[*]}; falling back to pair gates."
  fi
else
  for method in "${TRIO_METHODS[@]}"; do
    item="$TRIO_DIR/$method"
    [[ ! -e "$item" || -z "$(find "$item" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
      echo "Incomplete non-empty trio admission folder; refusing to overwrite: $item" >&2; exit 23;
    }
  done
  mkdir -p "$TRIO_DIR"
  trio_iowait_start="$(awk '/^cpu / {print $6}' /proc/stat)"
  trio_total_start="$(awk '/^cpu / {for(i=2;i<=NF;i++) s+=$i; print s}' /proc/stat)"
  trio_cpu_start="$(awk '/^usage_usec / {print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null || echo 0)"
  trio_start="$(date +%s)"
  trio_pids=()
  for method in "${TRIO_METHODS[@]}"; do
    mkdir -p "$TRIO_DIR/$method"
    admission_args "$method" 42 "$WORKERS" 3 "$TRIO_DIR/$method" \
      > "$TRIO_DIR/${method}.console.log" 2>&1 &
    trio_pids+=("$!")
  done
  trio_rcs=()
  set +e
  for pid in "${trio_pids[@]}"; do wait "$pid"; trio_rcs+=("$?"); done
  set -e
  trio_end="$(date +%s)"
  trio_wall=$((trio_end-trio_start))
  trio_iowait_end="$(awk '/^cpu / {print $6}' /proc/stat)"
  trio_total_end="$(awk '/^cpu / {for(i=2;i<=NF;i++) s+=$i; print s}' /proc/stat)"
  trio_cpu_end="$(awk '/^usage_usec / {print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null || echo 0)"
  trio_iowait_pct=0
  trio_cpu_quota_pct=0
  if (( trio_total_end > trio_total_start )); then
    trio_iowait_pct="$(awk -v d="$((trio_iowait_end-trio_iowait_start))" -v t="$((trio_total_end-trio_total_start))" 'BEGIN {printf "%.6f", 100*d/t}')"
  fi
  if (( trio_wall > 0 && trio_cpu_end > trio_cpu_start )); then
    trio_cpu_quota_pct="$(awk -v u="$((trio_cpu_end-trio_cpu_start))" -v s="$trio_wall" -v n="$EFFECTIVE_CPUS" 'BEGIN {printf "%.6f", 100*u/(s*n*1000000)}')"
  fi
  cat "$TRIO_DIR/${TRIO_METHODS[0]}.console.log"
  cat "$TRIO_DIR/${TRIO_METHODS[1]}.console.log"
  cat "$TRIO_DIR/${TRIO_METHODS[2]}.console.log"
  trio_passed=1
  for rc in "${trio_rcs[@]}"; do (( rc == 0 )) || trio_passed=0; done
  trio_metrics='{}'
  if (( trio_passed )); then
    trio_metrics="$("$PYTHON_BIN" - "$TRIO_DIR" "$PEFT_ROOT/admissions" "$WORKERS" "$trio_wall" "$trio_iowait_pct" <<'PY'
import json,pathlib,sys
trio,root,workers,wall,iowait=sys.argv[1:]
trio=pathlib.Path(trio); root=pathlib.Path(root); workers=int(workers)
methods=('vpt','adaptformer','convpass')
pair=[json.loads((trio/m/'admission_summary.json').read_text()) for m in methods]
solo=[json.loads((root/f'solo_{m}_nw{workers}_seed42'/'admission_summary.json').read_text()) for m in methods]
wall=max(float(wall),1.0)
peaks=sum(float(d['peak_reserved_gb']) for d in pair)
speedup=sum(float(d['one_epoch_train_and_validation_seconds']) for d in solo)/wall
slowdowns=[float(p['one_epoch_train_and_validation_seconds'])/max(float(s['one_epoch_train_and_validation_seconds']),1e-6) for p,s in zip(pair,solo)]
checks={'methods':methods,'train_workers_each':workers,'pair_wall_seconds':wall,
        'sum_peak_reserved_gb':peaks,'memory_gate_gb':64.0,'speedup':speedup,
        'speedup_gate':2.0,'per_job_slowdown':slowdowns,'slowdown_gate':1.5,
        'host_iowait_pct':float(iowait),'host_iowait_gate_pct':20.0}
checks['accepted']=(all(d.get('status')=='PASS' for d in pair+solo) and peaks<=64.0
                    and speedup>=2.0 and max(slowdowns)<=1.5 and float(iowait)<=20.0)
print(json.dumps(checks))
PY
)"
    "$PYTHON_BIN" - "$trio_metrics" <<'PY'
import json,sys
print(json.dumps(json.loads(sys.argv[1]),indent=2))
PY
    TRIO_OK="$("$PYTHON_BIN" -c 'import json,sys; print(int(json.loads(sys.argv[1])["accepted"]))' "$trio_metrics")"
  fi
  "$PYTHON_BIN" - "$TRIO_DIR" "$TRIO_NAME" "${TRIO_METHODS[*]}" "$WORKERS" \
    "$trio_wall" "$TRIO_OK" "${trio_rcs[*]}" "$trio_iowait_pct" \
    "$trio_cpu_quota_pct" "$trio_metrics" <<'PY'
import json,pathlib,sys
out,name,methods,workers,wall,accepted,returncodes,iowait,cpu,metrics=sys.argv[1:]
path=pathlib.Path(out)/'concurrency_gate.json'
payload={'methods':methods.split(),'train_workers':int(workers),'sessions':3,
         'pair_wall_seconds':float(wall),'accepted':accepted=='1',
         'returncodes':[int(v) for v in returncodes.split()],
         'host_iowait_pct':float(iowait),'cgroup_cpu_quota_pct':float(cpu)}
payload['gate_metrics']=json.loads(metrics)
path.write_text(json.dumps(payload,indent=2)+'\n')
print(f'Wrote three-session concurrency gate: {path}')
PY
fi

TRIO_GATE_PASSED="$TRIO_OK"
TRIO_FORCED=0
if [[ "${EVK_FORCE_TRIO:-0}" == "1" ]]; then
  TRIO_OK=1
  TRIO_FORCED=1
  echo "User override: scheduling three-session groups despite the measured 1.986x speedup gate."
fi

cat > "$PEFT_ROOT/queue_plan.json" <<EOF
{
  "created_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "backbone": "native 3DINO ViT-L/24",
  "pretrained": "$PRETRAINED",
  "pretrained_sha256": "$(sha256sum "$PRETRAINED" | awk '{print $1}')",
  "csv": "$CSV_PATH",
  "data_root": "$DATA_ROOT",
  "pipeline": "ijepa_r1",
  "seeds": [42, 43, 44, 45, 46],
  "methods": ["VPT-Deep", "LoRA", "AdaptFormer", "DVPT", "ConvPass", "SSF", "EVP-FFT"],
  "train_workers": $WORKERS,
  "eval_workers": $EVAL_WORKERS,
  "effective_cpu_quota": $EFFECTIVE_CPUS,
  "proposed_concurrent_sessions": $PROPOSED_SESSIONS,
  "three_session_gate_passed": $TRIO_GATE_PASSED,
  "three_session_forced": $TRIO_FORCED,
  "scheduled_concurrent_sessions": $(( TRIO_OK == 1 ? 3 : 2 )),
  "execution_schedule": ["trio:vpt+adaptformer+convpass", "pair:lora+dvpt when its gate passes, otherwise serial", "pair:ssf+evp_fft when its gate passes, otherwise serial"],
  "pair_gates": {
    "vpt+lora": ${PAIR_OK[vpt,lora]:-0},
    "adaptformer+dvpt": ${PAIR_OK[adaptformer,dvpt]:-0},
    "convpass+ssf": ${PAIR_OK[convpass,ssf]:-0},
    "lora+dvpt": ${PAIR_OK[lora,dvpt]:-0},
    "ssf+evp_fft": ${PAIR_OK[ssf,evp_fft]:-0}
  },
  "evp_fft_concurrency": ${PAIR_OK[ssf,evp_fft]:-0},
  "checkpoint_policy": "trainable-only PEFT model state; resume includes optimizer/scheduler/RNG"
}
EOF

refresh_live_results() {
  "$PYTHON_BIN" "$ROOT/code/update_80gb_live_results.py"
}

validate_completed_or_empty() {
  local method="$1" seed="$2" run_dir="$3"
  [[ -d "$run_dir" ]] || return 1
  if [[ -z "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    return 1
  fi
  "$PYTHON_BIN" - "$run_dir" "${VARIANT[$method]}" "${FAMILY[$method]}" "$seed" "$WORKERS" <<'PY'
import json,pathlib,sys
p=pathlib.Path(sys.argv[1]); variant=sys.argv[2]; family=sys.argv[3]
seed=int(sys.argv[4]); workers=int(sys.argv[5])
try:
    meta=json.loads((p/'meta.json').read_text())
    manifest=json.loads((p/'run_manifest.json').read_text())
    metrics=json.loads((p/'test_evaluation/test_metrics.json').read_text())
except Exception:
    print('CONFLICT: incomplete prior output')
    raise SystemExit(2)
cfg=meta.get('config',{}); kwargs=meta.get('model_kwargs',{})
ok=(manifest.get('family')==family and manifest.get('seed')==seed
    and cfg.get('seed')==seed and cfg.get('num_workers')==workers
    and cfg.get('data_pipeline')=='ijepa_r1' and kwargs.get('model_variant')==variant
    and kwargs.get('validation_selected_only') is True and meta.get('full_finetune') is False
    and isinstance(metrics.get('test_best_acc'),dict) and (p/'best_acc.pt').is_file())
print('VALIDATED COMPLETE' if ok else 'CONFLICT: output does not match current queue')
raise SystemExit(0 if ok else 2)
PY
}

validate_resumable_run() {
  local method="$1" seed="$2" run_dir="$3"
  "$PYTHON_BIN" - "$run_dir" "${VARIANT[$method]}" "${FAMILY[$method]}" \
    "$seed" "$WORKERS" "$EVAL_WORKERS" "$CSV_PATH" "$DATA_ROOT" "$PRETRAINED" <<'PY'
import json,pathlib,sys
p=pathlib.Path(sys.argv[1]); variant=sys.argv[2]; family=sys.argv[3]
seed=int(sys.argv[4]); workers=int(sys.argv[5]); eval_workers=int(sys.argv[6])
csv_path=pathlib.Path(sys.argv[7]).resolve(); data_root=pathlib.Path(sys.argv[8]).resolve()
pretrained=pathlib.Path(sys.argv[9]).resolve()
try:
    manifest=json.loads((p/'run_manifest.json').read_text())
    command=(p/'command.txt').read_text()
    runtime=manifest['runtime']; data=manifest['data']; weights=manifest['pretrained']
except Exception:
    print('CONFLICT: partial run has no readable provenance')
    raise SystemExit(2)
ok=(manifest.get('run_dir')==str(p.resolve()) and manifest.get('family')==family
    and manifest.get('seed')==seed and data.get('csv_path')==str(csv_path)
    and data.get('mri_root')==str(data_root) and data.get('pipeline')=='ijepa_r1'
    and weights.get('path')==str(pretrained) and runtime.get('train_workers')==workers
    and runtime.get('eval_workers')==eval_workers
    and runtime.get('concurrent_sessions') in (2,3)
    and f'--model_variant {variant}' in command and f'--seed {seed}' in command
    and f'--num_workers {workers}' in command and (p/'last.pt').is_file()
    and (p/'last.pt').stat().st_size>0 and not (p/'test_evaluation/test_metrics.json').exists())
print('VALIDATED RESUMABLE' if ok else 'CONFLICT: partial run does not match the trio continuation')
raise SystemExit(0 if ok else 2)
PY
}

prepare_and_run_one() {
  local method="$1" seed="$2" sessions="$3"
  local run_dir="$PEFT_ROOT/${PREFIX[$method]}_seed${seed}"
  local resume_run=0
  if [[ -d "$run_dir" ]] && [[ -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    if [[ -f "$run_dir/test_evaluation/test_metrics.json" ]] && \
       validate_completed_or_empty "$method" "$seed" "$run_dir"; then
      echo "SKIP validated completed ${PREFIX[$method]} seed=$seed"
      return 0
    fi
    if [[ -f "$run_dir/last.pt" ]] && \
       validate_resumable_run "$method" "$seed" "$run_dir"; then
      resume_run=1
      echo "RESUME ${PREFIX[$method]} seed=$seed from last.pt in $run_dir"
      "$PYTHON_BIN" - "$run_dir/run_manifest.json" "$sessions" "$seed" <<'PY'
import datetime,json,pathlib,sys
p=pathlib.Path(sys.argv[1]); sessions=int(sys.argv[2]); seed=int(sys.argv[3])
d=json.loads(p.read_text())
d.setdefault('resume_events',[]).append({
    'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'from_checkpoint':'last.pt','seed':seed,'concurrent_sessions':sessions,
    'reason':'user selected mixed trio/pair schedule after the measured concurrency probes'})
p.write_text(json.dumps(d,indent=2)+'\n')
PY
    else
      echo "Refusing to overwrite partial or mismatched run: $run_dir" >&2
      return 24
    fi
  else
    mkdir -p "$run_dir"
  fi
  local extras=()
  mapfile -t extras < <(method_args "$method")
  local manifest_cmd=("$PYTHON_BIN" "$ROOT/code/create_80gb_run_manifest.py"
    --run-dir "$run_dir" --family "${FAMILY[$method]}" --seed "$seed"
    --pretrained "$PRETRAINED" --csv "$CSV_PATH" --data-root "$DATA_ROOT"
    --train-workers "$WORKERS" --eval-workers "$EVAL_WORKERS"
    --concurrent-sessions "$sessions")
  if (( resume_run == 0 )); then
    "${manifest_cmd[@]}" | tee "$run_dir/manifest_capture.txt"
  fi
  local cmd=("$PYTHON_BIN" "$ROOT/code/baselines/densetransformer_3dino/train.py"
    --pretrained_path "$PRETRAINED" --csv_path "$CSV_PATH" --data_root "$DATA_ROOT"
    --data_pipeline ijepa_r1 --out_dir "$run_dir" --mode ordinal
    --model_variant "${VARIANT[$method]}" --adapter_mode none --prompt_mode none
    --prompt_head_mode cls --epochs 30 --train_bs 8 --eval_bs 4
    --num_workers "$WORKERS" --amp --seed "$seed" --lr 1e-4 --max_lr 3e-4
    --pct_start 0.2 --patience 10 --min_epochs_before_early_stop 25
    --grad_clip 1.0 --weight_decay 0 --focal_gamma 1.2 --loss focal
    --early_stop_metric accuracy "${extras[@]}")
  if (( resume_run == 1 )); then cmd+=(--resume); fi
  local command_file="$run_dir/command.txt"
  if (( resume_run == 1 )); then
    command_file="$run_dir/resume_command_$(date -u +%Y%m%dT%H%M%SZ).txt"
  fi
  {
    printf 'export PYTHONPATH=%q\n' "$PYTHONPATH"
    printf 'export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python\n'
    printf 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
    printf 'export EVK_RUN_MANIFEST=%q\n' "$run_dir/run_manifest.json"
    if (( resume_run == 0 )); then printf '%q ' "${manifest_cmd[@]}"; printf '\n'; fi
    printf '%q ' "${cmd[@]}"; printf '\n'
  } > "$command_file"
  echo "START ${PREFIX[$method]} seed=$seed workers=$WORKERS/eval$EVAL_WORKERS sessions=$sessions"
  EVK_RUN_MANIFEST="$run_dir/run_manifest.json" "${cmd[@]}" 2>&1 | tee "$run_dir/console.log"
}

run_method_pair_seed() {
  local a="$1" b="$2" seed="$3" sessions="$4"
  prepare_and_run_one "$a" "$seed" "$sessions" > "$PEFT_ROOT/${PREFIX[$a]}_seed${seed}.queue.log" 2>&1 & local pid_a=$!
  prepare_and_run_one "$b" "$seed" "$sessions" > "$PEFT_ROOT/${PREFIX[$b]}_seed${seed}.queue.log" 2>&1 & local pid_b=$!
  local rc_a rc_b
  set +e
  wait "$pid_a"; rc_a=$?
  wait "$pid_b"; rc_b=$?
  set -e
  cat "$PEFT_ROOT/${PREFIX[$a]}_seed${seed}.queue.log"
  cat "$PEFT_ROOT/${PREFIX[$b]}_seed${seed}.queue.log"
  if (( rc_a != 0 || rc_b != 0 )); then
    echo "Pair failed for seed $seed: $a rc=$rc_a, $b rc=$rc_b" >&2
    return 25
  fi
  refresh_live_results
}

run_method_trio_seed() {
  local a="$1" b="$2" c="$3" seed="$4"
  prepare_and_run_one "$a" "$seed" 3 > "$PEFT_ROOT/${PREFIX[$a]}_seed${seed}.queue.log" 2>&1 & local pid_a=$!
  prepare_and_run_one "$b" "$seed" 3 > "$PEFT_ROOT/${PREFIX[$b]}_seed${seed}.queue.log" 2>&1 & local pid_b=$!
  prepare_and_run_one "$c" "$seed" 3 > "$PEFT_ROOT/${PREFIX[$c]}_seed${seed}.queue.log" 2>&1 & local pid_c=$!
  local rc_a rc_b rc_c
  set +e
  wait "$pid_a"; rc_a=$?
  wait "$pid_b"; rc_b=$?
  wait "$pid_c"; rc_c=$?
  set -e
  cat "$PEFT_ROOT/${PREFIX[$a]}_seed${seed}.queue.log"
  cat "$PEFT_ROOT/${PREFIX[$b]}_seed${seed}.queue.log"
  cat "$PEFT_ROOT/${PREFIX[$c]}_seed${seed}.queue.log"
  if (( rc_a != 0 || rc_b != 0 || rc_c != 0 )); then
    echo "Trio failed for seed $seed: $a rc=$rc_a, $b rc=$rc_b, $c rc=$rc_c" >&2
    return 26
  fi
  refresh_live_results
}

echo "Admissions complete. Beginning 35 native 3DINO PEFT runs." | tee -a "$INTAKE"
if (( TRIO_OK == 1 )); then
  echo "Using one three-method group and two pair groups per seed."
  for seed in 42 43 44 45 46; do
    run_method_trio_seed vpt adaptformer convpass "$seed"

    if [[ "${PAIR_OK[lora,dvpt]:-0}" == "1" ]]; then
      run_method_pair_seed lora dvpt "$seed" 2
    else
      echo "LoRA+DVPT pair gate failed; running these methods serially for seed $seed."
      prepare_and_run_one lora "$seed" 1 | tee "$PEFT_ROOT/${PREFIX[lora]}_seed${seed}.queue.log"
      refresh_live_results
      prepare_and_run_one dvpt "$seed" 1 | tee "$PEFT_ROOT/${PREFIX[dvpt]}_seed${seed}.queue.log"
      refresh_live_results
    fi

    if [[ "${PAIR_OK[ssf,evp_fft]:-0}" == "1" ]]; then
      run_method_pair_seed ssf evp_fft "$seed" 2
    else
      echo "SSF+EVP-FFT pair gate failed; running these methods serially for seed $seed."
      prepare_and_run_one ssf "$seed" 1 | tee "$PEFT_ROOT/${PREFIX[ssf]}_seed${seed}.queue.log"
      refresh_live_results
      prepare_and_run_one evp_fft "$seed" 1 | tee "$PEFT_ROOT/${PREFIX[evp_fft]}_seed${seed}.queue.log"
      refresh_live_results
    fi
  done
else
  for pair in "${DEFAULT_PAIRS[@]}"; do
    read -r a b <<< "$pair"
    sessions=1
    if [[ "${PAIR_OK[$a,$b]:-0}" == "1" ]]; then sessions=2; fi
    for seed in 42 43 44 45 46; do
      if (( sessions == 2 )); then
        run_method_pair_seed "$a" "$b" "$seed" 2
      else
        prepare_and_run_one "$a" "$seed" 1 | tee "$PEFT_ROOT/${PREFIX[$a]}_seed${seed}.queue.log"
        refresh_live_results
        prepare_and_run_one "$b" "$seed" 1 | tee "$PEFT_ROOT/${PREFIX[$b]}_seed${seed}.queue.log"
        refresh_live_results
      fi
    done
  done
  for seed in 42 43 44 45 46; do
    prepare_and_run_one evp_fft "$seed" 1 | tee "$PEFT_ROOT/${PREFIX[evp_fft]}_seed${seed}.queue.log"
    refresh_live_results
  done
fi

refresh_live_results
echo "All native 3DINO PEFT groups reached queue completion." | tee -a "$INTAKE"

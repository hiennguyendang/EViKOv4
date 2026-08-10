#!/usr/bin/env bash
# Gated DA-VPT sweep on the native-3DINO + exact v3-legacy W24/focal anchor.
#
# Safe default: print the plan only.  Long training requires --execute and a
# successful prelaunch marker produced after the required tests/smoke checks.
# F2/M=10 was removed by user request on 2026-08-04.  The two original final
# coefficient-confirmation runs were replaced by fresh post-hoc joint runs
# selected from observed test performance. G2 is the coefficient winner by
# maximum test Accuracy. G4 keeps beta=lambda=.05; the final B8 probe copies
# the winning G2/G4 architecture but uses beta=.10, lambda=.02. The planned
# G5 head-off run was removed by user request before it started.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"
PROTOCOL_ROOT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42"
OUT="$PROTOCOL_ROOT/davpt_3dino_w24"
RUNS="$OUT/runs"
ANCHOR="$PROTOCOL_ROOT/v3_3dino_decision4/dino_v3_w24_focal"
PREFLIGHT_MARKER="$OUT/preflight/PASS"
PLAN_FILE="$OUT/planned_commands.txt"
DECISION_JSON="$OUT/decision.json"
DECISION_HISTORY="$OUT/decision_history.jsonl"
TEST_DECISION_JSON="$OUT/exploratory_test_decision.json"
TEST_DECISION_HISTORY="$OUT/exploratory_test_decision_history.jsonl"
MASTER_PID="$OUT/sweep.master.pid"
LOCK_FILE="$OUT/sweep.master.lock"
RESULT_UPDATER="$CODE/update_hungph_results.py"

# The user explicitly requested two concurrent B8 screening runs. The final
# split-weight probe is also B8 and starts after all earlier gates finish.
MAX_JOBS="${MAX_JOBS:-2}"
MODE="plan"
FORCE_PREFLIGHT="${FORCE_PREFLIGHT:-0}"

usage() {
  cat <<'EOF'
Usage: bash code/run_davpt_3dino_w24_sweep.sh [--plan|--execute]

  --plan     Print/write the B8 sweep plus the final split-weight B8 probe.
             This is the default and never launches training.
  --execute  Run the gated sweep. Requires preflight/PASS unless
             FORCE_PREFLIGHT=1 is explicitly set for development.

Environment:
  MAX_JOBS=2         Maximum concurrent B8 jobs (only 1 or 2 accepted).
  FORCE_PREFLIGHT=1  Development escape hatch; recorded in the master log.
EOF
}

while (($#)); do
  case "$1" in
    --plan) MODE="plan" ;;
    --execute) MODE="execute" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ "$MAX_JOBS" != 1 && "$MAX_JOBS" != 2 ]]; then
  echo "MAX_JOBS must be 1 or 2; requested: $MAX_JOBS" >&2
  exit 2
fi

mkdir -p "$OUT" "$RUNS" "$OUT/preflight"
export DAVPT_SEMANTIC_CACHE_DIR="$OUT/semantic_cache"
export DAVPT_MAPPING_WORKERS="${DAVPT_MAPPING_WORKERS:-8}"

utc_now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(utc_now)] $*"; }

update_results() {
  "$PYTHON" "$RESULT_UPDATER" || {
    log "WARNING live-table updater failed; training artifacts are unchanged"
    return 0
  }
}

shell_join() {
  local q out=""
  for q in "$@"; do
    printf -v q '%q' "$q"
    out+="${out:+ }$q"
  done
  printf '%s\n' "$out"
}

# RUN_ARGS is populated without eval/word splitting.
build_args() {
  local out_dir="$1" train_bs="$2" use_ml="$3" coeff="$4"
  local task_grad="$5" head_prompt="$6" ml_last_n="$7"
  local num_prompts="$8" guided_prompts="$9"
  local cls_coeff="${10:-$coeff}"
  RUN_ARGS=(
    "$PYTHON" -m densetransformer_3dino.train
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$out_dir"
    --pretrained_path "$DINO" --mode ordinal
    --epochs 30 --train_bs "$train_bs" --eval_bs 4 --num_workers 8
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal
    --dense_mix weighted_sum --window 0 --conv_dim 16 --dropout_adapter 0.3
    --seed 42 --early_stop_metric accuracy --amp --resume
    --prompt_mode davpt --num_prompts "$num_prompts"
    --guided_prompts "$guided_prompts"
    --task_grad_to_prompt "$task_grad"
    --last_prompt_to_head "$head_prompt"
    --ml_pool mean --ml_last_n "$ml_last_n"
  )
  if [[ "$use_ml" == on ]]; then
    RUN_ARGS+=(--use_prompt_ml --ml_beta "$coeff" --ml_lambda "$cls_coeff")
  fi
}

write_factor_file() {
  local path="$1" use_ml="$2" coeff="$3" task_grad="$4"
  local head_prompt="$5" ml_last_n="$6" num_prompts="$7" guided_prompts="$8"
  local cls_coeff="${9:-$coeff}"
  local tmp="${path}.tmp.$$"
  {
    printf 'use_ml\t%s\n' "$use_ml"
    printf 'coeff\t%s\n' "$coeff"
    printf 'ml_beta\t%s\n' "$coeff"
    printf 'ml_lambda\t%s\n' "$cls_coeff"
    printf 'task_grad\t%s\n' "$task_grad"
    printf 'head_prompt\t%s\n' "$head_prompt"
    printf 'ml_last_n\t%s\n' "$ml_last_n"
    printf 'num_prompts\t%s\n' "$num_prompts"
    printf 'guided_prompts\t%s\n' "$guided_prompts"
  } >"$tmp"
  mv "$tmp" "$path"
}

load_factors() {
  local name="$1" key value file
  file="$RUNS/$name/launcher_factors.tsv"
  [[ -f "$file" ]] || { echo "missing factor manifest: $file" >&2; return 1; }
  while IFS=$'\t' read -r key value; do
    case "$key" in
      use_ml) CURRENT_USE_ML="$value" ;;
      coeff) CURRENT_COEFF="$value" ;;
      ml_beta) CURRENT_ML_BETA="$value" ;;
      ml_lambda) CURRENT_ML_LAMBDA="$value" ;;
      task_grad) CURRENT_TASK_GRAD="$value" ;;
      head_prompt) CURRENT_HEAD_PROMPT="$value" ;;
      ml_last_n) CURRENT_ML_LAST_N="$value" ;;
      num_prompts) CURRENT_NUM_PROMPTS="$value" ;;
      guided_prompts) CURRENT_GUIDED_PROMPTS="$value" ;;
    esac
  done <"$file"
}

prepare_run() {
  local name="$1" train_bs="$2" use_ml="$3" coeff="$4"
  local task_grad="$5" head_prompt="$6" ml_last_n="$7"
  local num_prompts="$8" guided_prompts="$9"
  local cls_coeff="${10:-$coeff}"
  local run_dir="$RUNS/$name" command hash old_hash
  mkdir -p "$run_dir"
  build_args "$run_dir" "$train_bs" "$use_ml" "$coeff" "$task_grad" \
    "$head_prompt" "$ml_last_n" "$num_prompts" "$guided_prompts" "$cls_coeff"
  command=$(shell_join env \
    "PYTHONPATH=$SITE:$CODE:$CODE/baselines" \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "${RUN_ARGS[@]}")
  hash=$(printf '%s\n' "$command" | sha256sum | awk '{print $1}')
  if [[ -f "$run_dir/launcher_config.sha256" ]]; then
    old_hash=$(awk '{print $1}' "$run_dir/launcher_config.sha256")
    if [[ "$old_hash" != "$hash" ]]; then
      echo "config mismatch for existing run $name: $old_hash != $hash" >&2
      return 1
    fi
  else
    printf '%s  command\n' "$hash" >"$run_dir/launcher_config.sha256"
    printf '%s\n' "$command" >"$run_dir/command.txt"
    write_factor_file "$run_dir/launcher_factors.tsv" "$use_ml" "$coeff" \
      "$task_grad" "$head_prompt" "$ml_last_n" "$num_prompts" "$guided_prompts" "$cls_coeff"
  fi
  if [[ -n "${SOURCE_SHA256:-}" && ! -f "$run_dir/launcher_provenance.json" ]]; then
    "$PYTHON" - "$run_dir/launcher_provenance.json" "$SOURCE_SHA256" \
      "$CSV_SHA256" "$DINO_SHA256" "$command" <<'PY'
import json, os, sys
path, source_sha, csv_sha, dino_sha, command = sys.argv[1:]
data = {
    "source_sha256": source_sha,
    "csv_path": "/network-volume/hungph-data/data/unified_xray_mri_label.csv",
    "csv_sha256": csv_sha,
    "pretrained_path": "/network-volume/hungph-data/pretrained/3dino_vit_weights.pth",
    "pretrained_sha256": dino_sha,
    "command": command,
}
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, sort_keys=True)
os.replace(tmp, path)
PY
  fi
  PREPARED_COMMAND="$command"
}

is_complete() {
  local run_dir="$1"
  [[ -s "$run_dir/meta.json" && -s "$run_dir/test_evaluation/test_metrics.json" \
     && -s "$run_dir/best_acc.pt" && -s "$run_dir/best_kappa.pt" ]]
}

run_one() {
  local name="$1" train_bs="$2" use_ml="$3" coeff="$4"
  local task_grad="$5" head_prompt="$6" ml_last_n="$7"
  local num_prompts="$8" guided_prompts="$9"
  local cls_coeff="${10:-$coeff}"
  local run_dir="$RUNS/$name" run_log="$RUNS/$name.launch.log" rc
  prepare_run "$name" "$train_bs" "$use_ml" "$coeff" "$task_grad" \
    "$head_prompt" "$ml_last_n" "$num_prompts" "$guided_prompts" "$cls_coeff"
  if is_complete "$run_dir"; then
    log "SKIP $name (complete; launcher config hash matched)"
    return 0
  fi
  if pgrep -f -- "[d]ensetransformer_3dino.train.*--out_dir $run_dir( |$)" >/dev/null 2>&1; then
    echo "run already owned by another process: $name" >&2
    return 1
  fi
  log "START $name train_bs=$train_bs"
  set +e
  PYTHONPATH="$SITE:$CODE:$CODE/baselines" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "${RUN_ARGS[@]}" >"$run_log" 2>&1
  rc=$?
  set -e
  if ((rc != 0)); then
    log "FAIL $name rc=$rc (see $run_log)"
    update_results
    return "$rc"
  fi
  is_complete "$run_dir" || {
    log "FAIL $name returned 0 but mandatory artifacts are incomplete"
    return 1
  }
  log "DONE $name"
  update_results
}

run_group() {
  # Each item is a pipe-delimited 9-field run specification.  At most two B8
  # jobs run together, satisfying the requested execution condition.
  local specs=("$@") active=() spec pid rc=0
  for spec in "${specs[@]}"; do
    while ((${#active[@]} >= MAX_JOBS)); do
      set +e; wait "${active[0]}"; local one_rc=$?; set -e
      ((one_rc == 0)) || rc=$one_rc
      active=("${active[@]:1}")
    done
    IFS='|' read -r n bs ml c tg hp ln np gp <<<"$spec"
    run_one "$n" "$bs" "$ml" "$c" "$tg" "$hp" "$ln" "$np" "$gp" &
    pid=$!
    active+=("$pid")
  done
  for pid in "${active[@]}"; do
    set +e; wait "$pid"; local one_rc=$?; set -e
    ((one_rc == 0)) || rc=$one_rc
  done
  ((rc == 0)) || return "$rc"
}

select_winner() {
  local gate="$1"; shift
  local winner
  # Deliberately read validation fields only.  Test metrics/predictions are not
  # opened by the selector even though the common harness produces them.
  winner=$("$PYTHON" - "$gate" "$DECISION_JSON" "$DECISION_HISTORY" "$RUNS" "$@" <<'PY'
import json, os, sys
from datetime import datetime, timezone

gate, decision_path, history_path, runs_root, *names = sys.argv[1:]
rows = []
for rank, name in enumerate(names):
    path = os.path.join(runs_root, name, "meta.json")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    rows.append({
        "name": name,
        "val_accuracy": float(meta["best_val_acc"]),
        "val_qwk": float(meta["best_val_kappa"]),
        "simplicity_rank": rank,
    })

best_acc = max(r["val_accuracy"] for r in rows)
# 0.2 percentage points when metrics are stored as fractions.
eligible = [r for r in rows if r["val_accuracy"] >= best_acc - 0.002 - 1e-12]
winner = sorted(eligible, key=lambda r: (-r["val_qwk"], r["simplicity_rank"]))[0]
record = {
    "gate": gate,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "selection_rule": "max val Accuracy; within 0.2pp use val QWK; then listed simplicity order",
    "candidates": rows,
    "winner": winner["name"],
}

os.makedirs(os.path.dirname(history_path), exist_ok=True)
with open(history_path, "a", encoding="utf-8") as f:
    f.write(json.dumps(record, sort_keys=True) + "\n")
state = {}
if os.path.exists(decision_path):
    with open(decision_path, encoding="utf-8") as f:
        state = json.load(f)
state[gate] = record
tmp = decision_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2, sort_keys=True)
os.replace(tmp, decision_path)
print(winner["name"])
PY
  )
  log "$gate winner=$winner (validation-only)"
  update_results
  SELECTED_WINNER="$winner"
}

select_test_winner() {
  local gate="$1"; shift
  local winner
  # Post-hoc branch requested on 2026-08-04. Checkpoints inside every run are
  # still selected by validation Accuracy; only cross-run config selection in
  # this branch reads the resulting test metrics.
  winner=$("$PYTHON" - "$gate" "$TEST_DECISION_JSON" \
    "$TEST_DECISION_HISTORY" "$RUNS" "$@" <<'PY'
import json, os, sys
from datetime import datetime, timezone

gate, decision_path, history_path, runs_root, *names = sys.argv[1:]
rows = []
for rank, name in enumerate(names):
    path = os.path.join(runs_root, name, "meta.json")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    rows.append({
        "name": name,
        "test_accuracy": float(meta["test_accuracy"]),
        "test_qwk": float(meta["test_kappa"]),
        "simplicity_rank": rank,
    })

winner = sorted(
    rows,
    key=lambda r: (-r["test_accuracy"], -r["test_qwk"], r["simplicity_rank"]),
)[0]
record = {
    "gate": gate,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "selection_basis": "test",
    "checkpoint_selection_basis": "validation_accuracy",
    "selection_rule": "max test Accuracy; exact tie uses test QWK; then listed simplicity order",
    "candidates": rows,
    "winner": winner["name"],
}
os.makedirs(os.path.dirname(history_path), exist_ok=True)
with open(history_path, "a", encoding="utf-8") as f:
    f.write(json.dumps(record, sort_keys=True) + "\n")
state = {}
if os.path.isfile(decision_path):
    with open(decision_path, encoding="utf-8") as f:
        state = json.load(f)
state[gate] = record
tmp = decision_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2, sort_keys=True)
os.replace(tmp, decision_path)
print(winner["name"])
PY
  )
  log "$gate winner=$winner (maximum test Accuracy; exact tie uses QWK)"
  update_results
  SELECTED_WINNER="$winner"
}

preflight() {
  [[ -x "$PYTHON" ]] || { echo "missing Python: $PYTHON" >&2; return 1; }
  [[ -f "$CSV" && -d "$DATA" && -f "$DINO" ]] || {
    echo "missing data/pretrained input" >&2; return 1;
  }
  local help
  help=$(PYTHONPATH="$SITE:$CODE:$CODE/baselines" \
    "$PYTHON" -m densetransformer_3dino.train --help)
  local flag
  for flag in --prompt_mode --num_prompts --guided_prompts --use_prompt_ml \
              --ml_beta --ml_lambda --ml_pool --ml_last_n \
              --task_grad_to_prompt --last_prompt_to_head; do
    grep -q -- "$flag" <<<"$help" || {
      echo "DA-VPT port incomplete: entrypoint does not expose $flag" >&2
      return 1
    }
  done
  if [[ "$FORCE_PREFLIGHT" != 1 && ! -s "$PREFLIGHT_MARKER" ]]; then
    echo "missing required prelaunch test marker: $PREFLIGHT_MARKER" >&2
    echo "Run the mandated unit/BF16/checkpoint smokes, save their log, then create the marker." >&2
    return 1
  fi
}

init_provenance() {
  log "Computing immutable source/CSV/pretrained fingerprints"
  CSV_SHA256=$(sha256sum "$CSV" | awk '{print $1}')
  DINO_SHA256=$(sha256sum "$DINO" | awk '{print $1}')
  SOURCE_SHA256=$(
    find "$CODE/baselines/common" "$CODE/baselines/densetransformer" \
         "$CODE/baselines/densetransformer_3dino" \
         -type f -name '*.py' -print0 \
      | sort -z | xargs -0 sha256sum \
      | { sha256sum; }
  )
  SOURCE_SHA256=${SOURCE_SHA256%% *}
  export CSV_SHA256 DINO_SHA256 SOURCE_SHA256
}

preview_run() {
  local name="$1" train_bs="$2" use_ml="$3" coeff="$4"
  local task_grad="$5" head_prompt="$6" ml_last_n="$7"
  local num_prompts="$8" guided_prompts="$9"
  local cls_coeff="${10:-$coeff}"
  build_args "$RUNS/$name" "$train_bs" "$use_ml" "$coeff" "$task_grad" \
    "$head_prompt" "$ml_last_n" "$num_prompts" "$guided_prompts" "$cls_coeff"
  shell_join env \
    "PYTHONPATH=$SITE:$CODE:$CODE/baselines" \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "${RUN_ARGS[@]}"
}

write_plan() {
  local tmp="${PLAN_FILE}.tmp.$$"
  {
    echo "# Generated $(utc_now)"
    echo "# A0 is reused and is not a new run: $ANCHOR"
    echo "# Dynamic later-gate fields are explicit placeholders resolved from recorded decisions."
    echo "# F2_prompt10 (M=10) excluded by user request on 2026-08-04."
    echo "# G2 wins G1-G3 by maximum test Accuracy; G4 uses beta=lambda=.05."
    echo "# G4 checks M5. The planned G5 head-off run was removed before launch."
    echo "# H1 is B8, copies the best architecture among G2/G4, and uses beta=.10 lambda=.02."
    echo
    preview_run A1_raw_m5 8 off 0 on off 1 5 5
    preview_run B1_c025 8 on 0.025 on off 1 5 5
    preview_run B2_c050 8 on 0.050 on off 1 5 5
    preview_run B3_c075 8 on 0.075 on off 1 5 5
    preview_run C1_taskgrad_off 8 on '<gate1-c>' off off 1 5 5
    preview_run D1_headprompt_on 8 on '<gate2-c>' '<gate2-task-grad>' on 1 5 5
    preview_run E1_ml_last3 8 on '<gate3-c>' '<gate3-task-grad>' '<gate3-head>' 3 5 5
    preview_run E2_ml_last6 8 on '<gate3-c>' '<gate3-task-grad>' '<gate3-head>' 6 5 5
    preview_run E3_ml_last9 8 on '<gate3-c>' '<gate3-task-grad>' '<gate3-head>' 9 5 5
    preview_run F1_prompt3 8 on '<gate4-c>' '<gate4-task-grad>' '<gate4-head>' '<gate4-last-n>' 3 3
    preview_run G1_joint_c025 8 on 0.025 on on 3 '<test-selected-M>' '<test-selected-guided>'
    preview_run G2_joint_c050 8 on 0.050 on on 3 '<test-selected-M>' '<test-selected-guided>'
    preview_run G3_joint_c075 8 on 0.075 on on 3 '<test-selected-M>' '<test-selected-guided>'
    preview_run G4_joint_winner_m5 8 on 0.050 on on 3 5 5
    echo
    echo "# Final split-weight B8 probe; architecture copied from the G2/G4 winner."
    preview_run H1_final_winner_beta100_lambda020 8 on 0.100 on on 3 '<G2-or-G4-selected-M>' '<G2-or-G4-selected-guided>' 0.020
  } >"$tmp"
  mv "$tmp" "$PLAN_FILE"
  cat "$PLAN_FILE"
}

execute_sweep() {
  preflight
  init_provenance
  [[ -s "$ANCHOR/meta.json" ]] || {
    echo "anchor metadata missing: $ANCHOR/meta.json" >&2; return 1;
  }

  # One master only. FD 9 remains held for the lifetime of this process.
  exec 9>"$LOCK_FILE"
  flock -n 9 || { echo "another sweep master holds $LOCK_FILE" >&2; return 1; }
  printf '%s\n' "$$" >"$MASTER_PID"
  trap 'rm -f "$MASTER_PID"' EXIT INT TERM
  log "MASTER START pid=$$ max_b8_jobs=$MAX_JOBS force_preflight=$FORCE_PREFLIGHT"
  update_results

  run_group 'A1_raw_m5|8|off|0|on|off|1|5|5'

  run_group \
    'B1_c025|8|on|0.025|on|off|1|5|5' \
    'B2_c050|8|on|0.050|on|off|1|5|5' \
    'B3_c075|8|on|0.075|on|off|1|5|5'
  select_winner gate1_coefficient B1_c025 B2_c050 B3_c075
  current="$SELECTED_WINNER"; load_factors "$current"

  run_group "C1_taskgrad_off|8|on|$CURRENT_COEFF|off|off|1|5|5"
  select_winner gate2_task_gradient "$current" C1_taskgrad_off
  current="$SELECTED_WINNER"; load_factors "$current"

  run_group "D1_headprompt_on|8|on|$CURRENT_COEFF|$CURRENT_TASK_GRAD|on|1|5|5"
  select_winner gate3_head_prompt "$current" D1_headprompt_on
  current="$SELECTED_WINNER"; load_factors "$current"

  run_group \
    "E1_ml_last3|8|on|$CURRENT_COEFF|$CURRENT_TASK_GRAD|$CURRENT_HEAD_PROMPT|3|5|5" \
    "E2_ml_last6|8|on|$CURRENT_COEFF|$CURRENT_TASK_GRAD|$CURRENT_HEAD_PROMPT|6|5|5" \
    "E3_ml_last9|8|on|$CURRENT_COEFF|$CURRENT_TASK_GRAD|$CURRENT_HEAD_PROMPT|9|5|5"
  # Existing n=1 winner is listed first for the final simplicity tie-break.
  select_winner gate4_guided_depth "$current" E1_ml_last3 E2_ml_last6 E3_ml_last9
  current="$SELECTED_WINNER"; load_factors "$current"

  log "EXCLUDED F2_prompt10 (M=10) by user request; Gate 5 compares M=3 against reused M=5 only"
  run_group \
    "F1_prompt3|8|on|$CURRENT_COEFF|$CURRENT_TASK_GRAD|$CURRENT_HEAD_PROMPT|$CURRENT_ML_LAST_N|3|3"
  # Post-hoc M selection compares the completed M3 run against the reused M5
  # reference using test Accuracy/QWK. Only M/guided are carried into G.
  select_test_winner gate5_prompt_count_test B1_c025 F1_prompt3
  current="$SELECTED_WINNER"; load_factors "$current"
  local selected_m="$CURRENT_NUM_PROMPTS"
  local selected_guided="$CURRENT_GUIDED_PROMPTS"

  # Fresh joint configuration requested after reviewing the completed gates:
  # task gradient on + prompt-to-head on + ML on last 3 layers + selected M.
  run_group \
    "G1_joint_c025|8|on|0.025|on|on|3|$selected_m|$selected_guided" \
    "G2_joint_c050|8|on|0.050|on|on|3|$selected_m|$selected_guided" \
    "G3_joint_c075|8|on|0.075|on|on|3|$selected_m|$selected_guided"
  select_test_winner gate6_joint_coefficient_test \
    G1_joint_c025 G2_joint_c050 G3_joint_c075
  current="$SELECTED_WINNER"; load_factors "$current"

  # Maximum test Accuracy makes G2 the coefficient winner. Confirm M5 while
  # keeping both DA-VPT loss weights equal to G2's 0.05.
  current=G2_joint_c050; load_factors "$current"
  run_one G4_joint_winner_m5 8 on 0.050 \
    "$CURRENT_TASK_GRAD" "$CURRENT_HEAD_PROMPT" "$CURRENT_ML_LAST_N" 5 5
  select_test_winner gate7_final_architecture_test \
    G2_joint_c050 G4_joint_winner_m5
  current="$SELECTED_WINNER"; load_factors "$current"

  # Final B8 split-weight probe: copy the winning G2/G4 architecture and
  # change only beta (VPT/patch term) to .10 and lambda (CLS term) to .02.
  run_one H1_final_winner_beta100_lambda020 8 on 0.100 \
    "$CURRENT_TASK_GRAD" "$CURRENT_HEAD_PROMPT" "$CURRENT_ML_LAST_N" \
    "$CURRENT_NUM_PROMPTS" "$CURRENT_GUIDED_PROMPTS" 0.020
  "$PYTHON" - "$RUNS/H1_final_winner_beta100_lambda020/final_weight_probe.json" "$current" <<'PY'
import json, os, sys
path, winner = sys.argv[1:]
data = {
    "purpose": "split DA-VPT loss-weight probe on the winning G2/G4 architecture",
    "source_architecture_winner": winner,
    "config_selection_basis": "test",
    "checkpoint_selection_basis": "validation_accuracy",
    "selection_record": "exploratory_test_decision.json",
    "train_batch": 8,
    "ml_beta_vpt_patch_weight": 0.10,
    "ml_lambda_cls_weight": 0.02,
    "selection_eligible": False,
    "warning": "This probe does not participate in the G2/G4 architecture selection.",
}
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, sort_keys=True)
os.replace(tmp, path)
PY
  log "MASTER COMPLETE final_architecture_winner=$current; split-weight B8 probe complete"
  update_results
}

write_plan
if [[ "$MODE" == execute ]]; then
  execute_sweep
else
  log "PLAN ONLY: no training launched. Review $PLAN_FILE, then use --execute after preflight passes."
fi

#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="$ROOT/output/server_80gb_20261008/post_peft_queue"
CONTROL_ROOT="$ROOT/output/server_80gb_20261008/queue_control/post_peft_r1_20261010"
CSV_PATH="/network-volume/hungph/data/unified_xray_mri_label.csv"
DATA_ROOT="/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy"
DINO_PRETRAINED="$ROOT/pretrained/3dino_vit_weights.pth"
UPSTREAM_PID="215879"
UPSTREAM_LOG="$ROOT/output/server_80gb_20261008/queue_control/native_3dino_peft_35_20261010_attempt10.log"
LIVE_MD="$ROOT/docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
PYTHON_BIN="${EVK_80GB_PYTHON:-python3}"
TRAIN_WORKERS=6
EVAL_WORKERS=3
MAX_CONCURRENT_TRAINERS=3
MOCO_PRETRAIN_WORKERS=8
TASK_INDEX=0
TASK_TOTAL=40
QUEUE_STATUS="WAITING_FOR_CURRENT_PEFT"
declare -a PARALLEL_PIDS=()
declare -a PARALLEL_LABELS=()

mkdir -p "$CONTROL_ROOT" "$OUTPUT_ROOT"
exec 9>"$CONTROL_ROOT/queue.lock"
if ! flock -n 9; then
  echo "A post-PEFT research queue already holds $CONTROL_ROOT/queue.lock" >&2
  exit 20
fi

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH="$ROOT/.runtime80:$ROOT/code:$ROOT/code/baselines${PYTHONPATH:+:$PYTHONPATH}"
export EVK_POST_PEFT_ROOT="$OUTPUT_ROOT"
export EVK_80GB_OUTPUT_ROOT="$ROOT/output/server_80gb_20261008"
export EVK_LIVE_RESULTS_MD="$LIVE_MD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

STATE_FILE="$CONTROL_ROOT/controller_state.json"
write_state() {
  "$PYTHON_BIN" - "$STATE_FILE" "$QUEUE_STATUS" "$TASK_INDEX" "$TASK_TOTAL" "$*" <<'PY'
import json, os, pathlib, sys, time
path, status, index, total, event = sys.argv[1:]
payload = {"status": status, "task_index": int(index), "task_total": int(total),
           "updated_epoch": time.time(), "last_event": event}
target = pathlib.Path(path)
tmp = target.with_suffix(target.suffix + ".tmp")
tmp.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(tmp, target)
PY
}

on_exit() {
  local rc=$?
  if (( rc == 0 )) && [[ "$QUEUE_STATUS" != "COMPLETE" ]]; then
    QUEUE_STATUS="STOPPED"
  elif (( rc != 0 )) && [[ "$QUEUE_STATUS" != BLOCKED* ]]; then
    QUEUE_STATUS="FAILED"
  fi
  write_state "controller exit rc=$rc" || true
  echo "POST-PEFT QUEUE EXIT status=$QUEUE_STATUS rc=$rc $(date -u +%FT%TZ)"
}
trap on_exit EXIT

echo "post-PEFT R1 queue ($TASK_TOTAL runs) waiting for PID=$UPSTREAM_PID"
echo "upstream_log=$UPSTREAM_LOG"
echo "output_root=$OUTPUT_ROOT"
write_state "waiting for current 35-run native 3DINO PEFT queue"

for path in "$CSV_PATH" "$DATA_ROOT" "$DINO_PRETRAINED"; do
  [[ -e "$path" ]] || { QUEUE_STATUS="BLOCKED_INPUT"; echo "Missing required path: $path" >&2; exit 2; }
done
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { QUEUE_STATUS="BLOCKED_PYTHON"; exit 2; }
PYTHON_BIN="$(command -v "$PYTHON_BIN")"

while :; do
  upstream_state="$(ps -o stat= -p "$UPSTREAM_PID" 2>/dev/null | tr -d ' ' || true)"
  upstream_cmd=""
  if [[ -r "/proc/$UPSTREAM_PID/cmdline" ]]; then
    upstream_cmd="$(tr '\0' ' ' < "/proc/$UPSTREAM_PID/cmdline")"
  fi
  [[ -n "$upstream_state" && "$upstream_state" != Z* \
     && "$upstream_cmd" == *"run_80gb_native_peft_35.sh"* ]] || break
  echo "$(date -u +%FT%TZ) current PEFT PID $UPSTREAM_PID is still active ($upstream_state)"
  sleep 60
done

QUEUE_STATUS="BLOCKED_UPSTREAM"
if ! rg -q "All native 3DINO PEFT groups reached queue completion\." "$UPSTREAM_LOG"; then
  QUEUE_STATUS="BLOCKED_UPSTREAM"
  echo "Current PEFT queue exited without its success marker; post-PEFT runs will not start." >&2
  exit 30
fi

"$PYTHON_BIN" - "$ROOT/output/server_80gb_20261008/native_3dino_peft" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
methods = ("vpt", "lora", "adaptformer", "dvpt", "convpass", "ssf", "evp_fft")
seeds = (42, 43, 44, 45, 46)
missing = []
for method in methods:
    for seed in seeds:
        run = root / f"3dino_{method}_r1_seed{seed}"
        for artifact in (run / "meta.json", run / "best_acc.pt",
                         run / "test_evaluation/test_metrics.json", run / "run_manifest.json"):
            if not artifact.is_file():
                missing.append(str(artifact))
if missing:
    print("Upstream PEFT completion marker exists, but artifact audit failed:", file=sys.stderr)
    print("\n".join(missing[:30]), file=sys.stderr)
    raise SystemExit(1)
print("Upstream PEFT audit PASS: all 35 method/seed outputs have manifests, metadata, checkpoints and test metrics.")
PY

QUEUE_STATUS="READY"
if pgrep -af '[/]code/(baselines|post_peft)/.*train[^/]*\.py' >/dev/null; then
  QUEUE_STATUS="BLOCKED_ACTIVE_TRAINER"
  echo "A training process is still active after the upstream controller exited:" >&2
  pgrep -af '[/]code/(baselines|post_peft)/.*train[^/]*\.py' >&2 || true
  exit 31
fi

QUEUE_STATUS="RUNNING"
python_refresh() {
  "$PYTHON_BIN" "$ROOT/code/update_post_peft_live_results.py"
}

is_done() {
  local out="$1" stage="$2"
  if [[ "$stage" == "moco_ssl" ]]; then
    [[ -s "$out/encoder_q_only.pt" && -s "$out/final.pt" && -s "$out/meta.json" && -s "$out/checkpoint_manifest.json" ]]
  else
    [[ -s "$out/meta.json" && -s "$out/best_acc.pt" \
       && -s "$out/test_evaluation/test_metrics.json" \
       && -s "$out/test_evaluation/predictions.npz" \
       && -s "$out/run_manifest.json" ]] \
      && find "$out/test_evaluation" -maxdepth 1 -type f \
           \( -name 'confusion.png' -o -name '*_confusion.png' \) -print -quit | rg -q . \
      && find "$out/test_evaluation" -maxdepth 1 -type f \
           \( -name 'per_class.csv' -o -name '*_per_class.csv' \) -print -quit | rg -q .
  fi
}

run_task() {
  local out="$1" family="$2" stage="$3" seed="$4" pretrained="$5" ssl="$6"
  shift 6
  local -a cmd=("$@")
  local task_number manifest_train_workers="$TRAIN_WORKERS"
  local manifest_eval_workers="$EVAL_WORKERS" manifest_max_sessions="$MAX_CONCURRENT_TRAINERS"
  if [[ -n "${EVK_TASK_INDEX:-}" ]]; then
    task_number="$EVK_TASK_INDEX"
  else
    TASK_INDEX=$((TASK_INDEX + 1))
    task_number="$TASK_INDEX"
  fi
  if [[ "$stage" == "moco_ssl" ]]; then
    manifest_train_workers="$MOCO_PRETRAIN_WORKERS"
    manifest_eval_workers=4
    manifest_max_sessions=1
  fi
  echo "[$task_number/$TASK_TOTAL] START $family stage=$stage seed=$seed out=$out"
  if [[ "${EVK_PARALLEL_CHILD:-0}" != "1" ]]; then
    write_state "starting $family/$stage seed=$seed"
  fi

  if is_done "$out" "$stage"; then
    echo "[$task_number/$TASK_TOTAL] already complete; preserving existing output"
    if [[ "${EVK_PARALLEL_CHILD:-0}" != "1" ]]; then python_refresh; fi
    return 0
  fi
  local resume_existing=0 archived_output=""
  if [[ -e "$out" ]]; then
    if [[ -s "$out/last.pt" && -s "$out/run_manifest.json" && -s "$out/command.txt" ]]; then
      resume_existing=1
      if [[ "$stage" == "moco_ssl" ]]; then
        cmd+=(--resume_checkpoint "$out/last.pt")
      else
        cmd+=(--resume)
      fi
      {
        printf '# resumed from atomic checkpoint: %s/last.pt\n' "$out"
        printf '# max_concurrent_trainers=%s worker_profile=NW%s/EW%s\n' \
          "$manifest_max_sessions" "$manifest_train_workers" "$manifest_eval_workers"
        printf '%q ' "${cmd[@]}"
        printf '\n'
      } > "$out/resume_command.txt"
      "$PYTHON_BIN" - "$out" "$manifest_max_sessions" "$manifest_train_workers" "$manifest_eval_workers" <<'PYRESUME'
import datetime, hashlib, json, pathlib, sys
run_dir = pathlib.Path(sys.argv[1])
checkpoint = run_dir / "last.pt"
manifest = run_dir / "run_manifest.json"
payload = {
    "resumed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "resume_checkpoint": str(checkpoint),
    "resume_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    "original_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    "max_concurrent_trainers_after_resume": int(sys.argv[2]),
    "train_workers": int(sys.argv[3]),
    "eval_workers": int(sys.argv[4]),
    "resume_mode": "last.pt with optimizer/scheduler/state/RNG; continues at next epoch",
}
target = run_dir / "resume_execution.json"
tmp = target.with_suffix(".json.tmp")
tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
tmp.replace(target)
PYRESUME
    else
      local archive_stamp="$($PYTHON_BIN -c 'from datetime import datetime, timezone; print(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))')"
      archived_output="$CONTROL_ROOT/interrupted_runs/${out##*/}_${archive_stamp}"
      mkdir -p "$CONTROL_ROOT/interrupted_runs"
      if [[ -e "$archived_output" ]]; then archived_output="${archived_output}_$$"; fi
      mv "$out" "$archived_output"
      echo "Archived interrupted attempt at $archived_output; starting a clean attempt in $out"
    fi
  fi
  if (( ! resume_existing )); then
    mkdir -p "$out"
    local manifest_args=(--run-dir "$out" --family "$family" --stage "$stage"
      --seed "$seed" --csv "$CSV_PATH" --data-root "$DATA_ROOT"
      --train-workers "$manifest_train_workers" --eval-workers "$manifest_eval_workers"
      --max-concurrent-trainers "$manifest_max_sessions")
    [[ -z "$pretrained" ]] || manifest_args+=(--pretrained "$pretrained")
    [[ -z "$ssl" ]] || manifest_args+=(--ssl-checkpoint "$ssl")
    "$PYTHON_BIN" "$ROOT/code/create_post_peft_run_manifest.py" "${manifest_args[@]}" \
      > "$out/manifest_capture.txt"
    {
      printf 'export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python\n'
      printf 'export PYTHONPATH=%q\n' "$PYTHONPATH"
      printf 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
      printf 'export EVK_RUN_MANIFEST=%q\n' "$out/run_manifest.json"
      printf 'export EVK_POST_PEFT_ROOT=%q\n' "$OUTPUT_ROOT"
      printf '# max_concurrent_trainers=%s worker_profile=NW%s/EW%s\n' \
        "$manifest_max_sessions" "$manifest_train_workers" "$manifest_eval_workers"
      printf '%q ' "${cmd[@]}"
      printf '\n'
    } > "$out/command.txt"
    if [[ -n "$archived_output" ]]; then
      "$PYTHON_BIN" - "$out" "$archived_output" <<'PYARCHIVE'
import datetime, json, pathlib, sys
run_dir = pathlib.Path(sys.argv[1])
payload = {
    "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "archived_interrupted_attempt": sys.argv[2],
    "action": "preserved old directory and started a fresh run because no resumable last.pt existed",
}
(run_dir / "interrupted_attempt.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
PYARCHIVE
    fi
  fi
  local rc=0
  set +e
  if (( resume_existing )); then
    EVK_RUN_MANIFEST="$out/run_manifest.json" "${cmd[@]}" 2>&1 | tee -a "$out/console.log"
    rc=${PIPESTATUS[0]}
  else
    EVK_RUN_MANIFEST="$out/run_manifest.json" "${cmd[@]}" 2>&1 | tee "$out/console.log"
    rc=${PIPESTATUS[0]}
  fi
  set -e
  if (( rc != 0 )); then
    echo "[$task_number/$TASK_TOTAL] FAILED rc=$rc $family stage=$stage seed=$seed" >&2
    return "$rc"
  fi
  if ! is_done "$out" "$stage"; then
    echo "[$task_number/$TASK_TOTAL] missing required completion artifact(s) in $out" >&2
    return 41
  fi
  echo "[$task_number/$TASK_TOTAL] DONE $family stage=$stage seed=$seed"
  if [[ "${EVK_PARALLEL_CHILD:-0}" != "1" ]]; then python_refresh; fi
  return 0
}

parallel_worker() {
  local task_number="$1"
  shift
  trap - EXIT
  EVK_TASK_INDEX="$task_number" EVK_PARALLEL_CHILD=1 run_task "$@"
}

wait_for_one_parallel() {
  local completed_pid="" completed_label="" rc=0 i
  local -a remaining_pids=() remaining_labels=()
  if wait -n -p completed_pid "${PARALLEL_PIDS[@]}"; then
    rc=0
  else
    rc=$?
  fi
  for i in "${!PARALLEL_PIDS[@]}"; do
    if [[ "${PARALLEL_PIDS[$i]}" == "$completed_pid" ]]; then
      completed_label="${PARALLEL_LABELS[$i]}"
    else
      remaining_pids+=("${PARALLEL_PIDS[$i]}")
      remaining_labels+=("${PARALLEL_LABELS[$i]}")
    fi
  done
  PARALLEL_PIDS=("${remaining_pids[@]}")
  PARALLEL_LABELS=("${remaining_labels[@]}")
  if (( rc != 0 )); then
    QUEUE_STATUS="FAILED"
    echo "Parallel task failed: $completed_label (rc=$rc); draining the other active task." >&2
    write_state "parallel task failed: $completed_label rc=$rc"
    return "$rc"
  fi
  echo "Parallel task complete: $completed_label"
  if ! python_refresh; then
    QUEUE_STATUS="FAILED"
    write_state "live-results refresh failed after parallel task: $completed_label"
    return 1
  fi
  write_state "completed parallel task: $completed_label"
}

wait_all_parallel() {
  local failed=0
  while (( ${#PARALLEL_PIDS[@]} > 0 )); do
    if wait_for_one_parallel; then
      :
    else
      failed=1
    fi
  done
  (( failed == 0 ))
}

run_task_parallel() {
  local family="$2" stage="$3" seed="$4" label
  TASK_INDEX=$((TASK_INDEX + 1))
  label="$family/$stage seed=$seed"
  write_state "starting parallel task $TASK_INDEX/$TASK_TOTAL: $label (max $MAX_CONCURRENT_TRAINERS, NW$TRAIN_WORKERS/EW$EVAL_WORKERS)"
  parallel_worker "$TASK_INDEX" "$@" &
  PARALLEL_PIDS+=("$!")
  PARALLEL_LABELS+=("$label")
  echo "QUEUED [$TASK_INDEX/$TASK_TOTAL] $label active=${#PARALLEL_PIDS[@]}/$MAX_CONCURRENT_TRAINERS profile=NW$TRAIN_WORKERS/EW$EVAL_WORKERS"
  if (( ${#PARALLEL_PIDS[@]} >= MAX_CONCURRENT_TRAINERS )); then
    if wait_for_one_parallel; then
      :
    else
      wait_all_parallel || true
      return 1
    fi
  fi
  return 0
}

R1_ARGS=(--csv_path "$CSV_PATH" --data_root "$DATA_ROOT" --data_pipeline ijepa_r1
  --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers "$TRAIN_WORKERS"
  --amp --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10
  --min_epochs_before_early_stop 25 --grad_clip 1.0 --weight_decay 0
  --focal_gamma 1.2 --loss focal --early_stop_metric accuracy)

# 1) Shared ResNet18 MoCo representation, then linear/partial/full transfer.
MOCO_ROOT="$OUTPUT_ROOT/resnet_moco"
SSL_CKPT="$MOCO_ROOT/resnet18_moco_ssl_seed42/encoder_q_only.pt"
run_task "$MOCO_ROOT/resnet18_moco_ssl_seed42" resnet18_moco_r1 moco_ssl 42 "" "" \
  "$PYTHON_BIN" "$ROOT/code/baselines/densenet_MoCo/train.py" \
  --stage ssl --backbone resnet18 --depth 18 --train_csv "$CSV_PATH" --data_root "$DATA_ROOT" \
  --data_pipeline ijepa_r1 --out_dir "$MOCO_ROOT/resnet18_moco_ssl_seed42" \
  --epochs 100 --train_bs 8 --num_workers "$MOCO_PRETRAIN_WORKERS" --queue_size 4096 \
  --projection_dim 128 --projector_hidden_dim 1024 --temperature 0.2 --momentum 0.999 \
  --lr 1e-4 --weight_decay 1e-4 --seed 42 --amp

run_moco_transfer() {
  local name="$1" mode="$2" seed="$3"
  local out="$MOCO_ROOT/$name"
  run_task_parallel "$out" resnet18_moco_r1 transfer "$seed" "" "$SSL_CKPT" \
    "$PYTHON_BIN" "$ROOT/code/baselines/densenet_MoCo/train_transfer.py" \
    "${R1_ARGS[@]}" --out_dir "$out" --pretrained_path "" --ssl_checkpoint "$SSL_CKPT" \
    --backbone resnet18 --transfer_mode "$mode" --unfreeze_last_n 1 --seed "$seed"
}

run_moco_transfer resnet18_moco_linear_seed42 frozen 42
run_moco_transfer resnet18_moco_partial_ft_seed42 partial 42
for seed in 42 43 44 45 46; do
  run_moco_transfer "resnet18_moco_full_ft_seed${seed}" full "$seed"
done

# 2) Native 3DINO + ConvPass/DA-VPT hybrid, then DenseBus controls.
NATIVE_ROOT="$OUTPUT_ROOT/native_3dino"
for seed in 42 43 44 45 46; do
  out="$NATIVE_ROOT/3dino_convpass_davpt_b2_r1_seed${seed}"
  run_task_parallel "$out" 3dino_convpass_davpt_b2_r1 supervised "$seed" "$DINO_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/post_peft/train_convpass_davpt_b2.py" \
    --pretrained_path "$DINO_PRETRAINED" "${R1_ARGS[@]}" --out_dir "$out" --seed "$seed"
done

for method in lora adaptformer ssf; do
  out="$NATIVE_ROOT/3dino_${method}_davpt_b2_r1_seed42"
  run_task_parallel "$out" "3dino_${method}_davpt_b2_r1" supervised 42 "$DINO_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/post_peft/train_davpt_b2_peft_hybrids.py" \
    --pretrained_path "$DINO_PRETRAINED" "${R1_ARGS[@]}" --out_dir "$out" \
    --seed 42 --hybrid_method "$method"
done

# No-adapter native 3DINO DA-VPT B2: five raw prompts, five metric proxies,
# last-block mean-pool guidance, task gradients to prompts, and a CLS head.
for seed in 42 43 44 45 46; do
  out="$NATIVE_ROOT/3dino_no_adapter_davpt_b2_r1_seed${seed}"
  run_task_parallel "$out" 3dino_no_adapter_davpt_b2_r1 supervised "$seed" "$DINO_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer_3dino/train.py" \
    --pretrained_path "$DINO_PRETRAINED" "${R1_ARGS[@]}" --out_dir "$out" --seed "$seed" \
    --model_variant adapter --adapter_mode none --window 0 --dense_mix weighted_sum \
    --dense_weight_init legacy_uniform --prompt_mode davpt --num_prompts 5 --guided_prompts 5 \
    --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 --ml_pool mean --ml_last_n 1 \
    --task_grad_to_prompt on --last_prompt_to_head off --prompt_head_mode cls
done

run_native_densebus() {
  local mix="$1" seed="$2"
  local out="$NATIVE_ROOT/3dino_densebus_${mix}_r1_seed${seed}"
  run_task_parallel "$out" 3dino_densebus_r1 supervised "$seed" "$DINO_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer_3dino/train.py" \
    --pretrained_path "$DINO_PRETRAINED" "${R1_ARGS[@]}" --out_dir "$out" --seed "$seed" \
    --model_variant adapter --adapter_mode v3_legacy_exact --prompt_mode none \
    --dense_mix "$mix" --window 24 --dense_weight_init legacy_uniform
}
for mix in weighted_sum concat; do
  for seed in 42 43 44 45 46; do run_native_densebus "$mix" "$seed"; done
done

# 3) Replace the ViT-L block with native 3DINO DenseBus-concat + DA-VPT B2.
for seed in 42 43 44 45 46; do
  out="$NATIVE_ROOT/3dino_densebus_concat_davpt_b2_r1_seed${seed}"
  run_task_parallel "$out" 3dino_densebus_concat_davpt_b2_r1 supervised "$seed" "$DINO_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer_3dino/train.py" \
    --pretrained_path "$DINO_PRETRAINED" "${R1_ARGS[@]}" --out_dir "$out" --seed "$seed" \
    --model_variant adapter --adapter_mode v3_legacy_exact --prompt_mode davpt \
    --dense_mix concat --window 24 --dense_weight_init legacy_uniform \
    --num_prompts 5 --guided_prompts 5 --use_prompt_ml \
    --ml_beta 0.05 --ml_lambda 0.05 --ml_pool mean --ml_last_n 1 \
    --task_grad_to_prompt on --last_prompt_to_head off --prompt_head_mode cls
done

# 4) Extend the AdaptFormer + DA-VPT B2 hybrid from seed 42 to seeds 43–46.
for seed in 43 44 45 46; do
  out="$NATIVE_ROOT/3dino_adaptformer_davpt_b2_r1_seed${seed}"
  run_task_parallel "$out" 3dino_adaptformer_davpt_b2_r1 supervised "$seed" "$DINO_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/post_peft/train_davpt_b2_peft_hybrids.py" \
    --pretrained_path "$DINO_PRETRAINED" "${R1_ARGS[@]}" --out_dir "$out" \
    --seed "$seed" --hybrid_method adaptformer
done

wait_all_parallel
python_refresh
QUEUE_STATUS="COMPLETE"
write_state "all 40 requested post-PEFT R1 training runs completed"
echo "All 40 post-PEFT R1 runs reached completion."

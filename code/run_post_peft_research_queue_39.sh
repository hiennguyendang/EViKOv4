#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="$ROOT/output/server_80gb_20261008/post_peft_queue"
CONTROL_ROOT="$ROOT/output/server_80gb_20261008/queue_control/post_peft_r1_20261010"
CSV_PATH="/network-volume/hungph/data/unified_xray_mri_label.csv"
DATA_ROOT="/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy"
DINO_PRETRAINED="$ROOT/pretrained/3dino_vit_weights.pth"
VITL_PRETRAINED="$ROOT/pretrained/vit_large_patch16_224_orig_in21k.bin"
UPSTREAM_PID="215879"
UPSTREAM_LOG="$ROOT/output/server_80gb_20261008/queue_control/native_3dino_peft_35_20261010_attempt10.log"
LIVE_MD="$ROOT/docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
PYTHON_BIN="${EVK_80GB_PYTHON:-python3}"
TRAIN_WORKERS=6
EVAL_WORKERS=3
MAX_CONCURRENT_TRAINERS=2
MOCO_PRETRAIN_WORKERS=8
TASK_INDEX=0
TASK_TOTAL=44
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

echo "post-PEFT R1 queue (44 runs) waiting for PID=$UPSTREAM_PID"
echo "upstream_log=$UPSTREAM_LOG"
echo "output_root=$OUTPUT_ROOT"
write_state "waiting for current 35-run native 3DINO PEFT queue"

for path in "$CSV_PATH" "$DATA_ROOT" "$DINO_PRETRAINED" "$VITL_PRETRAINED"; do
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
  if [[ -e "$out" ]]; then
    echo "Refusing to overwrite incomplete output directory: $out" >&2
    return 40
  fi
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
  set +e
  EVK_RUN_MANIFEST="$out/run_manifest.json" "${cmd[@]}" 2>&1 | tee "$out/console.log"
  local rc=${PIPESTATUS[0]}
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

for method in lora adaptformer evp_fft ssf; do
  out="$NATIVE_ROOT/3dino_${method}_davpt_b2_r1_seed42"
  run_task_parallel "$out" "3dino_${method}_davpt_b2_r1" supervised 42 "$DINO_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/post_peft/train_davpt_b2_peft_hybrids.py" \
    --pretrained_path "$DINO_PRETRAINED" "${R1_ARGS[@]}" --out_dir "$out" \
    --seed 42 --hybrid_method "$method"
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

# 3) ViT-L ImageNet-21k 2D->3D admission, followed by the ViT-L study.
wait_all_parallel
VITL_PREFLIGHT="$CONTROL_ROOT/vitl_imagenet21k_preflight"
if [[ ! -s "$VITL_PREFLIGHT/manifest.json" ]]; then
  mkdir -p "$VITL_PREFLIGHT"
  printf '%q ' "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer/preflight_vitl.py" \
    --pretrained_path "$VITL_PRETRAINED" --out_dir "$VITL_PREFLIGHT" \
    --csv_path "$CSV_PATH" --batch 8 > "$VITL_PREFLIGHT/command.txt"
  echo "Running audited B8/BF16 ViT-L load/gradient preflight."
  "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer/preflight_vitl.py" \
    --pretrained_path "$VITL_PRETRAINED" --out_dir "$VITL_PREFLIGHT" \
    --csv_path "$CSV_PATH" --batch 8 2>&1 | tee "$VITL_PREFLIGHT/console.log"
  "$PYTHON_BIN" - "$VITL_PREFLIGHT/manifest.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
if d.get("status") != "PASS":
    raise SystemExit(f"ViT-L preflight did not pass: {d.get('status')}")
print("ViT-L preflight PASS")
PY
fi
"$PYTHON_BIN" - "$VITL_PREFLIGHT/manifest.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
if d.get("status") != "PASS":
    raise SystemExit(f"ViT-L preflight did not pass: {d.get('status')}")
PY
VITL_ROOT="$OUTPUT_ROOT/vitl"

run_vitl_densebus() {
  local mix="$1"
  local out="$VITL_ROOT/vitl_densebus_${mix}_r1_seed42"
  run_task_parallel "$out" vitl_densebus_r1 supervised 42 "$VITL_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer/train.py" \
    "${R1_ARGS[@]}" --pretrained_path "$VITL_PRETRAINED" --out_dir "$out" --seed 42 \
    --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64 \
    --adapter_mode conv_only --pre_adapter_mode conv_channel --post_adapter_mode conv_spatial \
    --window 24 --conv_dim 16 --dropout_adapter 0.3 --dense_mix "$mix" \
    --dense_weight_init legacy_uniform --pos_embed_strategy original \
    --patch_embed_strategy center_weighted --patch_rgb_reduce sum \
    --visual_prompt_strategy none --prompt_mode none --head_type softmax
}
run_vitl_densebus concat
run_vitl_densebus weighted_sum

run_vitl_peft() {
  local method="$1"
  local out="$VITL_ROOT/vitl_${method}_r1_seed42"
  local -a extras=()
  case "$method" in
    adaptformer) extras=(--adapter_down_dim 64) ;;
    convpass) extras=(--conv_dim 16) ;;
    dvpt) extras=(--num_prompts 50) ;;
    evp_fft) method=evp; out="$VITL_ROOT/vitl_evp_fft_r1_seed42"; extras=(--input_type fft --scale_factor 4 --freq_nums 0.25) ;;
    lora) extras=(--lora_r 4 --lora_alpha 4) ;;
    ssf) ;;
    vpt) extras=(--num_prompts 8 --prompt_dim 64 --deep_prompt) ;;
    *) echo "Unknown ViT-L PEFT method $method" >&2; return 2 ;;
  esac
  run_task_parallel "$out" vitl_peft_r1 supervised 42 "$VITL_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/baselines/$method/train.py" "${R1_ARGS[@]}" \
    --pretrained_path "$VITL_PRETRAINED" --out_dir "$out" --seed 42 \
    --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 "${extras[@]}"
}
for method in adaptformer convpass dvpt evp_fft lora ssf vpt; do run_vitl_peft "$method"; done

run_vitl_davpt_hybrid() {
  local method="$1"
  local out="$VITL_ROOT/vitl_${method}_davpt_b2_r1_seed42"
  run_task_parallel "$out" "vitl_${method}_davpt_b2_r1" supervised 42 "$VITL_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/post_peft/train_vitl_davpt_b2_peft_hybrids.py" \
    "${R1_ARGS[@]}" --pretrained_path "$VITL_PRETRAINED" --out_dir "$out" \
    --seed 42 --hybrid_method "$method"
}
for method in adaptformer convpass evp_fft lora ssf; do run_vitl_davpt_hybrid "$method"; done

run_vitl_davpt() {
  local label="$1" adapter="$2" window="$3"
  local out="$VITL_ROOT/$label"
  local -a adapter_args=(--adapter_mode "$adapter" --pre_adapter_mode "$adapter" --post_adapter_mode "$adapter" --window "$window")
  if [[ "$adapter" == "conv_only" ]]; then
    adapter_args=(--adapter_mode conv_only --pre_adapter_mode conv_channel --post_adapter_mode conv_spatial --window "$window" --conv_dim 16 --dropout_adapter 0.3)
  fi
  run_task_parallel "$out" vitl_davpt_b2_r1 supervised 42 "$VITL_PRETRAINED" "" \
    "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer/train.py" \
    "${R1_ARGS[@]}" --pretrained_path "$VITL_PRETRAINED" --out_dir "$out" --seed 42 \
    --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64 \
    "${adapter_args[@]}" --dense_mix weighted_sum --dense_weight_init legacy_uniform \
    --pos_embed_strategy original --patch_embed_strategy center_weighted --patch_rgb_reduce sum \
    --visual_prompt_strategy none --prompt_mode davpt --num_prompts 5 --guided_prompts 5 \
    --use_prompt_ml --ml_beta 0.05 --ml_lambda 0.05 --ml_pool mean --ml_layers last1 \
    --task_grad_to_prompt on --last_prompt_to_head off --head_type softmax
}
run_vitl_davpt vitl_densebus_winner_davpt_b2_r1_seed42 conv_only 24
run_vitl_davpt vitl_no_adapter_davpt_b2_r1_seed42 identity 0

out="$VITL_ROOT/vitl_linear_probe_r1_seed42"
run_task_parallel "$out" vitl_linear_probe_r1 supervised 42 "$VITL_PRETRAINED" "" \
  "$PYTHON_BIN" "$ROOT/code/baselines/densetransformer/train.py" \
  "${R1_ARGS[@]}" --pretrained_path "$VITL_PRETRAINED" --out_dir "$out" --seed 42 \
  --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64 \
  --adapter_mode identity --pre_adapter_mode identity --post_adapter_mode identity --window 0 \
  --dense_mix weighted_sum --pos_embed_strategy original --patch_embed_strategy center_weighted \
  --patch_rgb_reduce sum --visual_prompt_strategy none --prompt_mode none --head_type softmax

wait_all_parallel
python_refresh
QUEUE_STATUS="COMPLETE"
write_state "all 44 requested post-PEFT R1 training runs completed"
echo "All 44 post-PEFT R1 runs reached completion."

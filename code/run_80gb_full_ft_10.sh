#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy"
CSV_PATH="/network-volume/hungph/data/unified_xray_mri_label.csv"
PRETRAINED_ROOT="$ROOT/pretrained"
DINO_PATH="$PRETRAINED_ROOT/3dino_vit_weights.pth"
VITL_PATH="$PRETRAINED_ROOT/vit_large_patch16_224_orig_in21k.bin"
OUTPUT_ROOT="$ROOT/output/server_80gb_20261008"
FULL_FT_ROOT="$OUTPUT_ROOT/full_ft"
LIVE_MD="$ROOT/docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
PYTHON_BIN="${EVK_80GB_PYTHON:-python3}"

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH="$ROOT/.runtime80:$ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export EVK_80GB_OUTPUT_ROOT="$OUTPUT_ROOT"
export EVK_LIVE_RESULTS_MD="$LIVE_MD"

refresh_results() {
  EVK_80GB_OUTPUT_ROOT="$OUTPUT_ROOT" EVK_LIVE_RESULTS_MD="$LIVE_MD" \
    "$ROOT/code/watch_80gb_live_results.sh" --once
}
trap 'refresh_results >/dev/null 2>&1 || true' EXIT

mkdir -p "$FULL_FT_ROOT"
if [[ ! -d "$DATA_ROOT" || ! -f "$CSV_PATH" || ! -f "$DINO_PATH" || ! -f "$VITL_PATH" ]]; then
  echo "Required data or pretrained path is missing" >&2
  exit 2
fi

run_one() {
  local family="$1" seed="$2" pretrained="$3" entrypoint="$4"
  shift 4
  local run_dir="$FULL_FT_ROOT/${family}_r1_seed${seed}"
  local command_file="$run_dir/command.txt"
  if [[ -f "$run_dir/test_evaluation/test_metrics.json" ]]; then
    echo "SKIP completed run $family seed=$seed"
    return 0
  fi
  if [[ -d "$run_dir" ]] && [[ -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    if [[ ! -e "$run_dir/meta.json" ]] \
      && [[ ! -e "$run_dir/last.pt" ]] \
      && [[ ! -e "$run_dir/best_acc.pt" ]] \
      && [[ ! -e "$run_dir/admission_status.json" ]] \
      && ! grep -Eq 'START TRAIN|\[E[0-9]+\]' "$run_dir/training_log.txt" 2>/dev/null; then
      local archive="$run_dir/preflight_failures/attempt_$(date -u +%Y%m%dT%H%M%SZ)"
      mkdir -p "$archive"
      for artifact in command.txt console.log manifest_capture.txt run_manifest.json training_log.txt; do
        if [[ -f "$run_dir/$artifact" ]]; then cp -a "$run_dir/$artifact" "$archive/$artifact"; fi
      done
      echo "Archived import-only preflight failure under $archive"
    else
      echo "Refusing to overwrite non-empty run directory: $run_dir" >&2
      exit 3
    fi
  fi
  mkdir -p "$run_dir"

  local manifest_cmd=("$PYTHON_BIN" "$ROOT/code/create_80gb_run_manifest.py"
    --run-dir "$run_dir" --family "$family" --seed "$seed"
    --pretrained "$pretrained" --csv "$CSV_PATH" --data-root "$DATA_ROOT"
    --train-workers 8 --eval-workers 4)
  printf 'export PYTHONPATH=%q\n' "$PYTHONPATH" > "$command_file"
  printf 'export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python\n' >> "$command_file"
  printf '%q ' "${manifest_cmd[@]}" >> "$command_file"
  printf '\n' >> "$command_file"
  "${manifest_cmd[@]}" | tee "$run_dir/manifest_capture.txt"

  local cmd=("$PYTHON_BIN" "$ROOT/$entrypoint"
    --full_finetune
    --pretrained_path "$pretrained"
    --csv_path "$CSV_PATH"
    --data_root "$DATA_ROOT"
    --data_pipeline ijepa_r1
    --out_dir "$run_dir"
    --mode ordinal
    --epochs 30
    --train_bs 8
    --eval_bs 4
    --num_workers 8
    --amp
    --seed "$seed"
    --lr 1e-4
    --max_lr 3e-4
    --pct_start 0.2
    --patience 10
    --min_epochs_before_early_stop 25
    --grad_clip 1.0
    --weight_decay 0
    --focal_gamma 1.2
    --loss focal
    --early_stop_metric accuracy)
  if [[ "$family" == "3dino_vitl_native" ]]; then
    cmd+=(--adapter_mode none --window 0 --prompt_mode none --prompt_head_mode cls)
  else
    cmd+=(--dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64
      --adapter_mode identity --pre_adapter_mode identity --post_adapter_mode identity
      --pos_embed_strategy original --patch_embed_strategy center_weighted
      --patch_rgb_reduce sum --visual_prompt_strategy none --head_type softmax)
  fi
  if [[ "$seed" == "42" ]]; then
    cmd+=(--admission_then_continue --stop_after_epoch 1)
  fi

  printf 'export EVK_RUN_MANIFEST=%q\n' "$run_dir/run_manifest.json" >> "$command_file"
  printf '%q ' "${cmd[@]}" >> "$command_file"
  printf '\n' >> "$command_file"
  export EVK_RUN_MANIFEST="$run_dir/run_manifest.json"
  echo "START $family seed=$seed workers=train8/eval4 out=$run_dir"
  "${cmd[@]}" 2>&1 | tee "$run_dir/console.log"
  refresh_results
}

refresh_results
for seed in 42 43 44 45 46; do
  run_one 3dino_vitl_native "$seed" "$DINO_PATH" \
    "code/baselines/densetransformer_3dino/train.py"
done
for seed in 42 43 44 45 46; do
  run_one vitl_imagenet21k "$seed" "$VITL_PATH" \
    "code/baselines/densetransformer/train.py"
done

echo "All 10 full-finetuning runs completed."

#!/usr/bin/env bash
# Attribute the remaining GPU controls one at a time.  Baseline and full-strict
# pairs already exist; this runs only the three missing interventions.
set -u -o pipefail
ROOT=/network-volume/hungph-data/evk
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/eviko_gpu_control_matrix_20260817"
PY=/network-volume/hungph-data/mri_venv/bin/python
CODE="$ROOT/code"; BASE="$CODE/baselines"; SITE=/network-volume/hungph-data/evk_runtime/protocol_site
PROBE="$CODE/gpu_determinism_probe_site"
CSV=/network-volume/hungph-data/data/unified_xray_mri_label.csv
DATA=/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/
DINO=/network-volume/hungph-data/pretrained/3dino_vit_weights.pth
mkdir -p "$OUT"
find "$CODE/eviko_conv" -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$OUT/source_at_start.sha256"

common=(-m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --loss focal --epochs 30 --stop_after_epoch 1 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn --vpt_dualbus_fusion true_mix --vpt_base_mode no_base --vpt_mode context --vpt_generator pool --vpt_update base --prompt_head_mode cls --no_vpt_share_up)
run_one() {
  local label=$1
  local mode=$2
  local run="$OUT/$label"
  mkdir -p "$run"
  local -a e=("PYTHONPATH=$PROBE:$SITE:$CODE:$BASE" "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python" "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False")
  case "$mode" in
    cublas) e+=("CUBLAS_WORKSPACE_CONFIG=:4096:8");;
    tf32off) e+=("EVK_PROBE_DISABLE_TF32=1");;
    detalg_cublas) e+=("EVK_PROBE_DETERMINISTIC_ALGORITHMS=1" "CUBLAS_WORKSPACE_CONFIG=:4096:8");;
  esac
  env "${e[@]}" "$PY" "${common[@]}" --out_dir "$run" > "$run/training.stdout.log" 2>&1
  printf '%s\n' "$?" > "$run/exit_status.txt"
  tr '\r' '\n' < "$run/training.stdout.log" | rg '^\[E1\] train loss ' | head -1 > "$run/e1_summary.txt"
}
pair() {
  local mode=$1
  run_one "${mode}_a" "$mode" || true; run_one "${mode}_b" "$mode" || true
  "$PY" "$CODE/compare_checkpoint_semantics.py" "$OUT/${mode}_a/best.pt" "$OUT/${mode}_b/best.pt" > "$OUT/${mode}.semantic.json" && echo "PASS $mode" | tee -a "$OUT/RESULTS.txt" || echo "FAIL $mode" | tee -a "$OUT/RESULTS.txt"
}
pair cublas
pair tf32off
pair detalg_cublas
find "$CODE/eviko_conv" -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$OUT/source_at_end.sha256"
cmp "$OUT/source_at_start.sha256" "$OUT/source_at_end.sha256" && echo SOURCE_UNCHANGED >> "$OUT/RESULTS.txt" || echo SOURCE_CHANGED_DURING_AUDIT >> "$OUT/RESULTS.txt"

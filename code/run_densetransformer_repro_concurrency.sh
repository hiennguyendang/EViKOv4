#!/usr/bin/env bash
# Infrastructure controls:
#   A) two concurrent runs stop at E15;
#   B) both resume concurrently to E20;
#   C) a solo run stops at E15;
# The existing baseline/densetransformer is the uninterrupted concurrent anchor.
set -u

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/repro_concurrency"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITB="/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"

mkdir -p "$OUT"
cd "$CODE/baselines"

run_fresh() {
  local name="$1" stop_epoch="$2" out="$OUT/$1" log="$OUT/$1.log"
  mkdir -p "$out"
  if [[ -f "$out/.e${stop_epoch}_complete" ]]; then
    echo "SKIP $name fresh E$stop_epoch"
    return 0
  fi
  PYTHONPATH="$SITE:$CODE/baselines" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m densetransformer.train \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" \
    --pretrained_path "$VITB" --mode ordinal \
    --epochs 30 --stop_after_epoch "$stop_epoch" --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 \
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
    --seed 42 --early_stop_metric accuracy --amp >"$log" 2>&1
  local status=$?
  (( status == 0 )) && touch "$out/.e${stop_epoch}_complete"
  return "$status"
}

snapshot_e15() {
  local name="$1" out="$OUT/$1"
  [[ -f "$out/last_e15.pt" ]] || cp "$out/last.pt" "$out/last_e15.pt"
  [[ -f "$out/test_metrics_e15.json" ]] || \
    cp "$out/test_evaluation/test_metrics.json" "$out/test_metrics_e15.json"
  [[ -f "$out/meta_e15.json" ]] || cp "$out/meta.json" "$out/meta_e15.json"
}

resume_to_e20() {
  local name="$1" out="$OUT/$1" log="$OUT/$1.log"
  if [[ -f "$out/.e20_complete" ]]; then
    echo "SKIP $name resume E20"
    return 0
  fi
  snapshot_e15 "$name"
  PYTHONPATH="$SITE:$CODE/baselines" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m densetransformer.train \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" \
    --pretrained_path "$VITB" --mode ordinal \
    --epochs 30 --stop_after_epoch 20 --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 \
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
    --seed 42 --early_stop_metric accuracy --amp --resume >>"$log" 2>&1
  local status=$?
  (( status == 0 )) && touch "$out/.e20_complete"
  return "$status"
}

# Phase A: exactly two GPU training sessions.  Each requests NW8, matching the
# historical protocol and intentionally reproducing the observed oversubscription.
run_fresh dual_a 15 & p1=$!
run_fresh dual_b 15 & p2=$!
wait "$p1"; s1=$?
wait "$p2"; s2=$?
if (( s1 != 0 || s2 != 0 )); then
  echo "dual phase failed: dual_a=$s1 dual_b=$s2" >&2
  exit 1
fi

# Preserve the exact E15 resume sources before best/last artifacts can change.
snapshot_e15 dual_a
snapshot_e15 dual_b

# Phase B is disabled by default: the existing E4->E5 control and the accidental
# E15->E18 attempt both diverge immediately because checkpoint.py does not save
# RNG/DataLoader/worker state.  It is retained only as an explicit diagnostic.
if [[ "${RUN_BROKEN_RESUME_DIAGNOSTIC:-0}" == 1 ]]; then
  resume_to_e20 dual_a & p1=$!
  resume_to_e20 dual_b & p2=$!
  wait "$p1"; s1=$?
  wait "$p2"; s2=$?
  if (( s1 != 0 || s2 != 0 )); then
    echo "resume phase failed: dual_a=$s1 dual_b=$s2" >&2
    exit 1
  fi
else
  echo "SKIP E15->E20 resume diagnostic (known non-reproducible)"
fi

# Phase C: the original one-session E15 concurrency control.
run_fresh solo 15

"$PYTHON" "$CODE/compare_repro_runs.py"
"$PYTHON" "$CODE/update_hungph_results.py"

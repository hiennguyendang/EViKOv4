#!/usr/bin/env bash
# Four-run, two-wave decision design for 3DINO x legacy-v3 dense mixing/ordinal loss.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_3dino_decision4"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"

mkdir -p "$OUT"
cd "$CODE/baselines"

run_one() {
  local name="$1" mix="$2" window="$3" loss="$4"
  local out="$OUT/$name" log="$OUT/$name.log"
  mkdir -p "$out"
  if [[ -f "$out/test_evaluation/test_metrics.json" ]]; then
    echo "[$(date -u '+%F %T UTC')] SKIP $name (complete)"
    return 0
  fi
  echo "[$(date -u '+%F %T UTC')] START $name mix=$mix window=$window loss=$loss"
  PYTHONPATH="$SITE:$CODE:$CODE/baselines" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m densetransformer_3dino.train \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" \
    --pretrained_path "$DINO" --mode ordinal \
    --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 \
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
    --loss "$loss" --ordinal_weight 0 \
    --dense_mix "$mix" --window "$window" --dropout_adapter 0.3 \
    --seed 42 --early_stop_metric accuracy --amp >"$log" 2>&1
  echo "[$(date -u '+%F %T UTC')] DONE $name"
}

run_wave() {
  local wave="$1"
  shift
  echo "[$(date -u '+%F %T UTC')] WAVE $wave START"
  set +e
  run_one "$1" "$2" "$3" "$4" & first=$!
  run_one "$5" "$6" "$7" "$8" & second=$!
  wait "$first"; first_status=$?
  wait "$second"; second_status=$?
  set -e
  "$PYTHON" "$CODE/update_hungph_results.py" || true
  if (( first_status != 0 || second_status != 0 )); then
    echo "wave $wave failed: first=$first_status second=$second_status" >&2
    exit 1
  fi
  echo "[$(date -u '+%F %T UTC')] WAVE $wave COMPLETE"
}

# Highest-value wave: reproduce ordinal-CE, then isolate concat vs weighted sum.
run_wave 1 \
  dino_v3_c24_ordce concat 0 ordinal_ce \
  dino_v3_w24_ordce weighted_sum 0 ordinal_ce

# Controls required for mix x loss attribution, plus the numeric v3 window test.
run_wave 2 \
  dino_v3_w24_focal weighted_sum 0 focal \
  dino_v3_c12_ordce concat 12 ordinal_ce

echo "[$(date -u '+%F %T UTC')] 3DINO decision-4 complete"

#!/usr/bin/env bash
# Canonical ordinal-head comparison on the exact DenseTransformer-v3 backbone.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/ordinal_heads"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITB="/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"

mkdir -p "$OUT"
cd "$CODE/baselines"

run_one() {
  local name="$1" head="$2"
  local out="$OUT/$name" log="$OUT/$name.log"
  mkdir -p "$out"
  if [[ -f "$out/test_evaluation/test_metrics.json" ]]; then
    echo "[$(date -u '+%F %T UTC')] SKIP $name (complete)"
    return 0
  fi
  echo "[$(date -u '+%F %T UTC')] START $name"
  PYTHONPATH="$SITE:$CODE:$CODE/baselines" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m densetransformer.train \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" \
    --pretrained_path "$VITB" --mode ordinal \
    --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 \
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
    --head_type "$head" --loss "$head" \
    --seed 42 --early_stop_metric accuracy --amp >"$log" 2>&1
}

run_one densetransformer_coral coral & first=$!
run_one densetransformer_corn corn & second=$!
set +e
wait "$first"; first_status=$?
wait "$second"; second_status=$?
set -e
"$PYTHON" "$CODE/update_hungph_results.py" || true
if (( first_status != 0 || second_status != 0 )); then
  echo "ordinal pair failed: coral=$first_status corn=$second_status" >&2
  exit 1
fi
echo "[$(date -u '+%F %T UTC')] DenseTransformer ordinal-head pair complete"


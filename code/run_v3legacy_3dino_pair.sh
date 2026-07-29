#!/usr/bin/env bash
# Two audited backbone-only experiments after the solo reproducibility control.
# This script normally runs under code/run_after_dual_detached.sh (PPID=1/SID detached).
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_backbone_swap"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"

mkdir -p "$OUT"
cd "$CODE/baselines"

run_one() {
  local name="$1" loss="$2" ordinal_weight="$3"
  local out="$OUT/$name" log="$OUT/$name.log"
  mkdir -p "$out"
  if [[ -f "$out/test_evaluation/test_metrics.json" ]]; then
    echo "[$(date -u '+%F %T UTC')] SKIP $name (complete)"
    return 0
  fi
  echo "[$(date -u '+%F %T UTC')] START $name loss=$loss ordinal_weight=$ordinal_weight"
  PYTHONPATH="$SITE:$CODE:$CODE/baselines" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PYTHON" -m densetransformer_3dino.train \
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$out" \
    --pretrained_path "$DINO" --mode ordinal \
    --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10 \
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
    --loss "$loss" --ordinal_weight "$ordinal_weight" \
    --window 0 --dropout_adapter 0.3 \
    --seed 42 --early_stop_metric accuracy --amp >"$log" 2>&1
  echo "[$(date -u '+%F %T UTC')] DONE $name"
}

run_one v3legacy_3dino_focal focal 0 & first=$!
run_one v3legacy_3dino_focal_ord01 focal_ordinal 0.1 & second=$!
set +e
wait "$first"; first_status=$?
wait "$second"; second_status=$?
set -e

"$PYTHON" "$CODE/update_hungph_results.py" || true
if (( first_status != 0 || second_status != 0 )); then
  echo "3DINO pair failed: focal=$first_status focal_ord01=$second_status" >&2
  exit 1
fi
echo "[$(date -u '+%F %T UTC')] v3legacy-3DINO pair complete"

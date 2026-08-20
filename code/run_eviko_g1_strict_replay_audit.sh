#!/usr/bin/env bash
# Audit only: two fresh, deterministic E1 replays of the Phase-2 G1 EViKO path.
# This intentionally does not touch the Phase-2 queue or any existing run directory.
set -euo pipefail

ROOT=/network-volume/hungph-data/evk
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/eviko_g1_strict_replay_audit_20260817"
PY=/network-volume/hungph-data/mri_venv/bin/python
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE=/network-volume/hungph-data/evk_runtime/protocol_site
STRICT="$ROOT/code/strict_determinism_site"
CSV=/network-volume/hungph-data/data/unified_xray_mri_label.csv
DATA=/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/
DINO=/network-volume/hungph-data/pretrained/3dino_vit_weights.pth

mkdir -p "$OUT"
sha256sum "$CSV" "$DINO" "$CODE/eviko_conv/train.py" "$CODE/eviko_conv/model.py" > "$OUT/input_and_source.sha256"
{
  date -u +'%FT%TZ'
  "$PY" --version
  PYTHONPATH="$STRICT:$SITE:$CODE:$BASE" "$PY" - <<'PY'
import numpy, torch, tqdm
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('numpy', numpy.__version__, 'tqdm', tqdm.__version__)
PY
} > "$OUT/environment.txt"

run_one() {
  local label=$1
  local run="$OUT/$label"
  mkdir -p "$run"
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  EVK_STRICT_DETERMINISM=1 \
  PYTHONPATH="$STRICT:$SITE:$CODE:$BASE" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  "$PY" -m eviko_conv.train \
    --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" \
    --out_dir "$run" --loss focal --epochs 30 --stop_after_epoch 1 --train_bs 8 --num_workers 8 \
    --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp \
    --dense_mode full --dense_mix weighted_sum --dp 16 \
    --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn \
    --vpt_dualbus_fusion true_mix --vpt_base_mode no_base --vpt_mode context \
    --vpt_generator pool --vpt_update base --prompt_head_mode cls --no_vpt_share_up \
    > "$run/training.stdout.log" 2>&1
  tr '\r' '\n' < "$run/training.stdout.log" | rg '^\[E1\] train loss ' | head -1 > "$run/e1_summary.txt"
  test -s "$run/e1_summary.txt"
}

run_one strict_a
run_one strict_b
cmp "$OUT/strict_a/e1_summary.txt" "$OUT/strict_b/e1_summary.txt"
"$PY" "$CODE/compare_checkpoint_semantics.py" \
  "$OUT/strict_a/last.pt" "$OUT/strict_b/last.pt" \
  > "$OUT/last_checkpoint_semantics.json"
printf 'PASS: strict_a and strict_b have identical E1 summaries and complete last.pt semantics.\n' > "$OUT/RESULT.txt"

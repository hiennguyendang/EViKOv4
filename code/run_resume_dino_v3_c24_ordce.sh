#!/usr/bin/env bash
# Continue dino_v3_c24_ordce from E23 last.pt through the original E30 horizon.
# The decision-4 supervisor is paused while this continuation is active so its
# wave 2 cannot create a third simultaneous GPU training process.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_3dino_decision4"
RUN="$OUT/dino_v3_c24_ordce"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"
LOG="$OUT/dino_v3_c24_ordce.log"

if [[ ! -f "$RUN/last.pt" ]]; then
  echo "missing resume checkpoint: $RUN/last.pt" >&2
  exit 1
fi

supervisor_pid="${DECISION4_SUPERVISOR_PID:-}"
if [[ -z "$supervisor_pid" ]]; then
  supervisor_pid="$(pgrep -fo 'bash code/run_v3legacy_3dino_decision4[.]sh' || true)"
fi
supervisor_paused=0
resume_supervisor() {
  if (( supervisor_paused )) && kill -0 "$supervisor_pid" 2>/dev/null; then
    kill -CONT "$supervisor_pid" || true
    echo "[$(date -u '+%F %T UTC')] resumed decision-4 supervisor pid=$supervisor_pid" >>"$LOG"
  fi
}
trap resume_supervisor EXIT INT TERM

if [[ -n "$supervisor_pid" ]] && kill -0 "$supervisor_pid" 2>/dev/null; then
  kill -STOP "$supervisor_pid"
  supervisor_paused=1
  echo "[$(date -u '+%F %T UTC')] paused decision-4 supervisor pid=$supervisor_pid until c24 continuation finishes" >>"$LOG"
fi

echo "[$(date -u '+%F %T UTC')] RESUME dino_v3_c24_ordce from last.pt; E24-E30; patience=30" >>"$LOG"
cd "$CODE/baselines"
PYTHONPATH="$SITE:$CODE:$CODE/baselines" \
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
"$PYTHON" -m densetransformer_3dino.train \
  --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUN" \
  --pretrained_path "$DINO" --mode ordinal \
  --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 \
  --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 30 \
  --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
  --loss ordinal_ce --ordinal_weight 0 \
  --dense_mix concat --window 0 --dropout_adapter 0.3 \
  --seed 42 --early_stop_metric accuracy --amp --resume >>"$LOG" 2>&1

echo "[$(date -u '+%F %T UTC')] DONE resumed dino_v3_c24_ordce" >>"$LOG"
"$PYTHON" "$CODE/update_hungph_results.py" || true

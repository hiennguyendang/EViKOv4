#!/usr/bin/env bash
# Two fresh, serial E1→E10 controls under the current server/runtime.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
PY="/network-volume/hungph-data/mri_venv/bin/python"
CODE="$ROOT/code"
BASE="$CODE/baselines"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="$ROOT/../data/unified_xray_mri_label.csv"
DATA="$ROOT/../data/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="$ROOT/../pretrained/3dino_vit_weights.pth"
OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/repro_current_env_e10"
mkdir -p "$OUT"
now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now)] $*" | tee -a "$OUT/repro.log"; }
record() {
  local dir="$1"; shift
  mkdir -p "$dir"
  printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$@" > "$dir/command.txt"
  find "$CODE/eviko_conv" "$CODE/baselines/common" "$CODE/baselines/densetransformer_3dino" -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$dir/source_files.sha256"
  "$PY" - <<'PY' > "$dir/runtime.txt"
import platform, torch
print('python=', platform.python_version())
print('torch=', torch.__version__)
print('cuda=', torch.version.cuda)
print('cudnn=', torch.backends.cudnn.version())
PY
}

B2="$OUT/b2_davpt_e10"
record "$B2" "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$B2" --pretrained_path "$DINO" --mode ordinal --epochs 30 --stop_after_epoch 10 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --dense_mix weighted_sum --window 0 --conv_dim 16 --dropout_adapter 0.3 --seed 42 --early_stop_metric accuracy --amp --prompt_mode davpt --num_prompts 5 --guided_prompts 5 --task_grad_to_prompt on --last_prompt_to_head off --ml_pool mean --ml_last_n 1 --use_prompt_ml --ml_beta .050 --ml_lambda .050
log "START b2_davpt_e10"
PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$B2" --pretrained_path "$DINO" --mode ordinal --epochs 30 --stop_after_epoch 10 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --dense_mix weighted_sum --window 0 --conv_dim 16 --dropout_adapter 0.3 --seed 42 --early_stop_metric accuracy --amp --prompt_mode davpt --num_prompts 5 --guided_prompts 5 --task_grad_to_prompt on --last_prompt_to_head off --ml_pool mean --ml_last_n 1 --use_prompt_ml --ml_beta .050 --ml_lambda .050 > "$B2/training.stdout.log" 2>&1
[[ -s "$B2/last.pt" ]] || { log "BLOCKED b2_davpt_e10 no checkpoint"; exit 1; }
log "DONE b2_davpt_e10"

TM="$OUT/true_mix_e10"
record "$TM" "$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$TM" --loss focal --epochs 30 --stop_after_epoch 10 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn --vpt_dualbus_fusion true_mix --vpt_base_mode no_base --vpt_mode context --prompt_head_mode cls --no_vpt_share_up
log "START true_mix_e10"
PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$TM" --loss focal --epochs 30 --stop_after_epoch 10 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn --vpt_dualbus_fusion true_mix --vpt_base_mode no_base --vpt_mode context --prompt_head_mode cls --no_vpt_share_up > "$TM/training.stdout.log" 2>&1
[[ -s "$TM/last.pt" ]] || { log "BLOCKED true_mix_e10 no checkpoint"; exit 1; }
log "DONE true_mix_e10"
printf 'PASS %s\n' "$(now)" > "$OUT/complete"

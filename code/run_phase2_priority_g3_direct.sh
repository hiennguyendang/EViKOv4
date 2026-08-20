#!/usr/bin/env bash
# User-authorized direct continuation: reduced Phase-2 G3 only.
set -euo pipefail
ROOT=/network-volume/hungph-data/evk
CODE="$ROOT/code"
OUT_ROOT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814"
RUN="$OUT_ROOT/runs/phase2_priority_g3_cross_both_noshare_semantic_scalar"
PY=/network-volume/hungph-data/mri_venv/bin/python
SITE=/network-volume/hungph-data/evk_runtime/protocol_site
CSV=/network-volume/hungph-data/data/unified_xray_mri_label.csv
DATA=/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/
DINO=/network-volume/hungph-data/pretrained/3dino_vit_weights.pth

if [[ -e "$RUN" ]]; then
  echo "Refuse to overwrite existing run: $RUN" >&2
  exit 2
fi
mkdir -p "$RUN"
args=("$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO"
  --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUN" --loss focal --epochs 30
  --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42
  --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16
  --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn
  --vpt_dualbus_fusion concat_gated --vpt_base_mode semantic --vpt_mode context
  --vpt_generator cross --vpt_update scalar --prompt_head_mode cls --no_vpt_share_up
  --use_ml --guided_prompts 5 --ml_beta .05 --ml_lambda .05 --ml_layers last1)
cmd=(env "PYTHONPATH=$SITE:$CODE:$CODE/baselines" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "${args[@]}")
printf '%q ' "${cmd[@]}" > "$RUN/command.txt"; printf '\n' >> "$RUN/command.txt"
SOURCE_SHA=$(find "$CODE/eviko_conv" "$CODE/dense_weight_artifact.py" -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')
CSV_SHA=$(sha256sum "$CSV" | awk '{print $1}')
DINO_SHA=$(sha256sum "$DINO" | awk '{print $1}')
CMD_SHA=$(sha256sum "$RUN/command.txt" | awk '{print $1}')
RUN="$RUN" SOURCE_SHA="$SOURCE_SHA" CSV_SHA="$CSV_SHA" DINO_SHA="$DINO_SHA" CMD_SHA="$CMD_SHA" "$PY" - <<'PY'
import json, os
out=os.environ['RUN']
json.dump({
  'run':'phase2_priority_g3_cross_both_noshare_semantic_scalar',
  'status':'RUNNING', 'source_sha256':os.environ['SOURCE_SHA'],
  'csv_sha256':os.environ['CSV_SHA'], 'pretrained_sha256':os.environ['DINO_SHA'],
  'command_sha256':os.environ['CMD_SHA'],
  'selection':'user-fixed reduced chain: G3 cross/both, semantic, scalar',
  'g3_context':'KV=concat(H_pre,H_post,dim=tokens) directly; no true_mix/fusion gate in cross context',
  'davpt_config':{'M':5,'head':'cls','ml_layers':'last1','beta':.05,'lambda':.05},
}, open(out+'/launch_manifest.json','w'), indent=2, sort_keys=True)
PY
exec "${cmd[@]}" > "$RUN/training.stdout.log" 2>&1

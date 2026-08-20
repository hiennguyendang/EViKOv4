#!/usr/bin/env bash
# Detached hand-off: Phase-1 Run 10 -> fixed-mean control -> full Phase 2.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
BASE="$CODE/baselines"
PY="/network-volume/hungph-data/mri_venv/bin/python"
SITE="$ROOT/evk_runtime/protocol_site"
DATA_ROOT="/network-volume/hungph-data/data"
CSV="$DATA_ROOT/unified_xray_mri_label.csv"
DATA="$DATA_ROOT/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="$ROOT/../pretrained/3dino_vit_weights.pth"
ROOT_OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814"
RUNS="$ROOT_OUT/runs"
MASTER="$ROOT_OUT/phase1_master"
RUN10="$RUNS/phase1_run10_cross_pre_share_semantic_scalar"
OUT="$MASTER/post_run10_mean_phase2"
LOCK="$OUT/watcher.lock"
PREFLIGHT="$ROOT_OUT/preflight/3dino_fixed_mean_w24"

mkdir -p "$OUT" "$RUNS"
now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now)] $*" | tee -a "$OUT/watcher.log"; }
complete_eviko() { [[ -s "$1/meta.json" && -s "$1/best_acc.pt" && -s "$1/best_kappa.pt" && -s "$1/test_metrics.json" ]]; }
complete_baseline() { [[ -s "$1/meta.json" && -s "$1/best_acc.pt" && -s "$1/best_kappa.pt" && -s "$1/test_evaluation/test_metrics.json" ]]; }
source_hash() {
  find "$BASE/common" "$BASE/densetransformer_3dino" -type f -name '*.py' -print0 |
    sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
}
mark_blocked() {
  local name="$1" reason="$2" dir="$RUNS/$name"; mkdir -p "$dir"
  "$PY" - "$dir/blocked.json" "$reason" <<'PY'
import json, os, sys
path, reason=sys.argv[1:]; tmp=path+'.tmp.'+str(os.getpid())
with open(tmp,'w') as f: json.dump({'status':'BLOCKED','reason':reason},f,indent=2); f.write('\n')
os.replace(tmp,path)
PY
  log "BLOCKED $name: $reason"
}
write_provenance() {
  local dir="$1" command="$2" hash="$3" source="$4" manifest="${5:-$PREFLIGHT/manifest.json}"
  "$PY" - "$dir/launcher_provenance.json" "$command" "$hash" "$source" "$manifest" "$CSV" <<'PY'
import hashlib,json,os,sys
out,command,config_hash,source_hash,preflight,csv=sys.argv[1:]
def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
pretrained=command.split('--pretrained_path ',1)[1].split()[0]
v={'command':command,'launcher_config_sha256':config_hash,'source_sha256':source_hash,'csv_sha256':digest(csv),'pretrained_path':pretrained,'pretrained_sha256':digest(pretrained),'preflight_manifest':preflight}
tmp=out+'.tmp.'+str(os.getpid())
with open(tmp,'w') as f: json.dump(v,f,indent=2,sort_keys=True); f.write('\n')
os.replace(tmp,out)
PY
}
run_mean() {
  local name="phase1_followup_3dino_w24_fixed_mean" dir="$RUNS/phase1_followup_3dino_w24_fixed_mean" command hash src
  mkdir -p "$dir"
  if complete_baseline "$dir"; then log "SKIP $name (complete)"; return 0; fi
  command=$(printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$dir" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode v3_legacy_exact --dense_mix mean --window 0 --conv_dim 16 --dropout_adapter .3 --prompt_mode none)
  hash=$(printf '%s\n' "$command" | sha256sum | awk '{print $1}')
  if [[ -f "$dir/launcher_config.sha256" && "$(awk '{print $1}' "$dir/launcher_config.sha256")" != "$hash" ]]; then log "BLOCKED $name launcher config hash mismatch"; return 1; fi
  printf '%s  command\n' "$hash" > "$dir/launcher_config.sha256"; printf '%s\n' "$command" > "$dir/command.txt"
  src=$(source_hash); write_provenance "$dir" "$command" "$hash" "$src"
  log "START $name"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$dir" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode v3_legacy_exact --dense_mix mean --window 0 --conv_dim 16 --dropout_adapter .3 --prompt_mode none > "$dir/training.stdout.log" 2>&1
  complete_baseline "$dir" || { log "BLOCKED $name exited without complete artifacts"; return 1; }
  log "DONE $name"
}
run_forced_scalar() {
  local name="phase1_followup_3dino_w24_weighted_explore_commit" dir="$RUNS/phase1_followup_3dino_w24_weighted_explore_commit" command hash src manifest="$ROOT_OUT/preflight/3dino_explore_commit_w24/manifest.json"
  mkdir -p "$dir"
  if complete_baseline "$dir"; then log "SKIP $name (complete)"; return 0; fi
  command=$(printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$dir" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode v3_legacy_exact --dense_mix weighted_sum --dense_weight_init self_recency_softmax --dense_history_init_mass .2 --dense_history_decay .8 --dense_scalar_schedule explore_commit --dense_scalar_lr_mult 10 --dense_schedule_warmup_epochs 10 --dense_temperature_start 2 --dense_temperature_end .5 --window 0 --conv_dim 16 --dropout_adapter .3 --prompt_mode none)
  hash=$(printf '%s\n' "$command" | sha256sum | awk '{print $1}')
  if [[ -f "$dir/launcher_config.sha256" && "$(awk '{print $1}' "$dir/launcher_config.sha256")" != "$hash" ]]; then log "BLOCKED $name launcher config hash mismatch"; return 1; fi
  printf '%s  command\n' "$hash" > "$dir/launcher_config.sha256"; printf '%s\n' "$command" > "$dir/command.txt"
  src=$(source_hash); write_provenance "$dir" "$command" "$hash" "$src" "$manifest"
  log "START $name"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$dir" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode v3_legacy_exact --dense_mix weighted_sum --dense_weight_init self_recency_softmax --dense_history_init_mass .2 --dense_history_decay .8 --dense_scalar_schedule explore_commit --dense_scalar_lr_mult 10 --dense_schedule_warmup_epochs 10 --dense_temperature_start 2 --dense_temperature_end .5 --window 0 --conv_dim 16 --dropout_adapter .3 --prompt_mode none > "$dir/training.stdout.log" 2>&1
  complete_baseline "$dir" || { log "BLOCKED $name exited without complete artifacts"; return 1; }; log "DONE $name"
}
run_true_mix() {
  local name="phase1_followup_3dino_attnpool_both_noshare_true_mix" dir="$RUNS/phase1_followup_3dino_attnpool_both_noshare_true_mix" command hash src manifest="$ROOT_OUT/preflight/3dino_attnpool_true_mix_w24/manifest.json"
  mkdir -p "$dir"
  if complete_eviko "$dir"; then log "SKIP $name (complete)"; return 0; fi
  command=$(printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$dir" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn --vpt_dualbus_fusion true_mix --vpt_base_mode no_base --vpt_mode context --prompt_head_mode cls --no_vpt_share_up)
  hash=$(printf '%s\n' "$command" | sha256sum | awk '{print $1}')
  if [[ -f "$dir/launcher_config.sha256" && "$(awk '{print $1}' "$dir/launcher_config.sha256")" != "$hash" ]]; then log "BLOCKED $name launcher config hash mismatch"; return 1; fi
  printf '%s  command\n' "$hash" > "$dir/launcher_config.sha256"; printf '%s\n' "$command" > "$dir/command.txt"
  src=$(source_hash); write_provenance "$dir" "$command" "$hash" "$src" "$manifest"
  log "START $name"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$dir" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn --vpt_dualbus_fusion true_mix --vpt_base_mode no_base --vpt_mode context --prompt_head_mode cls --no_vpt_share_up > "$dir/training.stdout.log" 2>&1
  complete_eviko "$dir" || { log "BLOCKED $name exited without complete artifacts"; return 1; }; log "DONE $name"
}

if [[ -e "$LOCK" ]]; then log "KEEP existing post-Run-10 watcher"; exit 0; fi
printf '%s\n' "$$" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
printf 'pid=%s\nppid=%s\nsid=%s\npgid=%s\nstarted_at=%s\n' "$$" "$PPID" \
  "$(ps -o sid= -p $$ | tr -d ' ')" "$(ps -o pgid= -p $$ | tr -d ' ')" "$(now)" > "$OUT/process_identity.txt"
log "WAIT Phase-1 Run 10 completion"
while ! complete_eviko "$RUN10"; do sleep 15; done
log "RUN10 complete; START fixed-mean native-3DINO BF16 B8 preflight"
if [[ ! -s "$PREFLIGHT/PASS" ]]; then
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" "$CODE/preflight_dense_self_recency_3dino.py" --pretrained_path "$DINO" --out_dir "$PREFLIGHT" --batch 8 --dense_mix mean >> "$OUT/watcher.log" 2>&1 || true
fi
if [[ -s "$PREFLIGHT/PASS" ]]; then
  log "PASS fixed-mean preflight"; run_mean || mark_blocked phase1_followup_3dino_w24_fixed_mean "fixed-mean training did not complete"
else
  mark_blocked phase1_followup_3dino_w24_fixed_mean "fixed-mean native-3DINO BF16 preflight did not PASS"
fi
SCALAR_PREFLIGHT="$ROOT_OUT/preflight/3dino_explore_commit_w24"
TRUE_MIX_PREFLIGHT="$ROOT_OUT/preflight/3dino_attnpool_true_mix_w24"
if [[ ! -s "$SCALAR_PREFLIGHT/PASS" ]]; then
  log "START explore-commit scalar native-3DINO BF16 B8 preflight"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" "$CODE/preflight_dense_self_recency_3dino.py" --pretrained_path "$DINO" --out_dir "$SCALAR_PREFLIGHT" --batch 8 --dense_mix explore_commit >> "$OUT/watcher.log" 2>&1 || true
fi
if [[ -s "$SCALAR_PREFLIGHT/PASS" ]]; then run_forced_scalar || mark_blocked phase1_followup_3dino_w24_weighted_explore_commit "explore-commit scalar training did not complete"; else mark_blocked phase1_followup_3dino_w24_weighted_explore_commit "explore-commit BF16 preflight did not PASS"; fi
if [[ ! -s "$TRUE_MIX_PREFLIGHT/PASS" ]]; then
  log "START true-mix attention-pool native-3DINO BF16 B8 preflight"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" "$CODE/preflight_true_mix_attention_pool.py" --pretrained_path "$DINO" --out_dir "$TRUE_MIX_PREFLIGHT" --batch 8 >> "$OUT/watcher.log" 2>&1 || true
fi
if [[ -s "$TRUE_MIX_PREFLIGHT/PASS" ]]; then run_true_mix || mark_blocked phase1_followup_3dino_attnpool_both_noshare_true_mix "true-mix attention training did not complete"; else mark_blocked phase1_followup_3dino_attnpool_both_noshare_true_mix "true-mix BF16 preflight did not PASS"; fi
while [[ ! -s "$MASTER/phase1_complete" ]]; do sleep 2; done
log "HANDOFF to persistent Phase-2 queue"
exec "$CODE/run_phase2_continuous.sh" --resume-master "$MASTER"

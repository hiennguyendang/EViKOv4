#!/usr/bin/env bash
# Persistent Phase-1 DAG master.  It never treats a pair completion as the end
# of the queue: unresolved later nodes are recorded as a dependency wait.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
BASE="$CODE/baselines"
PY="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
DATA_ROOT="/network-volume/hungph-data/data"
PRETRAINED="/network-volume/hungph-data/pretrained"
CSV="$DATA_ROOT/unified_xray_mri_label.csv"
DATA="$DATA_ROOT/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITB="$PRETRAINED/vit_base_patch16_224_in21k.pth"
VITL="$PRETRAINED/vit_large_patch16_224_orig_in21k.pth"
DINO="$PRETRAINED/3dino_vit_weights.pth"
ROOT_OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814"
OUT="$ROOT_OUT/phase1_master"
RUNS="$ROOT_OUT/runs"
PREFLIGHT="$ROOT_OUT/preflight/phase1_ready_v2"
LOCK="$OUT/master.lock"
PIDFILE="$OUT/master.pid"

mkdir -p "$OUT" "$RUNS"
now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now)] $*" | tee -a "$OUT/master.log"; }

[[ -s "$PREFLIGHT/PASS" ]] || { log "BLOCKED missing preflight PASS: $PREFLIGHT"; exit 1; }
if [[ -e "$LOCK" ]]; then log "BLOCKED existing master lock: $LOCK"; exit 1; fi
printf '%s\n' "$$" >"$LOCK"
trap 'rm -f "$LOCK"' EXIT
printf '%s\n' "$$" >"$PIDFILE"

complete() {
  [[ -s "$1/meta.json" && -s "$1/best_acc.pt" && -s "$1/best_kappa.pt" && -s "$1/test_evaluation/test_metrics.json" ]]
}

run_one() {
  local name="$1"; shift
  local dir="$RUNS/$name" command hash source data pretrain
  mkdir -p "$dir"
  if complete "$dir"; then log "SKIP $name (complete)"; return 0; fi
  command=$(printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$@")
  hash=$(printf '%s\n' "$command" | sha256sum | awk '{print $1}')
  if [[ -f "$dir/launcher_config.sha256" ]] && [[ "$(awk '{print $1}' "$dir/launcher_config.sha256")" != "$hash" ]]; then
    log "BLOCKED $name launcher config hash mismatch"; return 1
  fi
  printf '%s  command\n' "$hash" >"$dir/launcher_config.sha256"
  printf '%s\n' "$command" >"$dir/command.txt"
  source=$(find "$BASE/common" "$BASE/densetransformer" "$BASE/densetransformer_3dino" -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')
  data=$(sha256sum "$CSV" | awk '{print $1}')
  pretrain=$(printf '%s' "$command" | grep -o -- '--pretrained_path [^ ]*' | awk '{print $2}')
  "$PY" - "$dir/launcher_provenance.json" "$command" "$hash" "$source" "$data" "$pretrain" <<'PY'
import hashlib, json, os, sys
p, cmd, config, source, data, pretrained = sys.argv[1:]
digest=hashlib.sha256()
with open(pretrained,'rb') as f:
    for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
d={"command":cmd,"launcher_config_sha256":config,"source_sha256":source,"csv_sha256":data,"pretrained_path":pretrained,
   "pretrained_sha256":digest.hexdigest(),
   "preflight_manifest":"/network-volume/hungph-data/evk/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/preflight/phase1_ready_v2/manifest.json"}
t=p+'.tmp.'+str(os.getpid())
with open(t,'w') as f: json.dump(d,f,indent=2,sort_keys=True); f.write('\n')
os.replace(t,p)
PY
  log "START $name"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$@" >"$dir/training.stdout.log" 2>&1
  log "DONE $name"
}

run1=("$PY" -m densetransformer.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_run1_vitb_gaussian_concat_davpt_g2" --pretrained_path "$VITB" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --dense_mix concat --window 12 --conv_dim 16 --dropout_adapter .3 --patch_embed_strategy center_weighted --patch_rgb_reduce sum --pos_embed_strategy original --prompt_mode davpt --num_prompts 3 --guided_prompts 3 --use_prompt_ml --ml_beta .05 --ml_lambda .05 --ml_pool mean --ml_layers last3 --task_grad_to_prompt on --last_prompt_to_head on)
run4=("$PY" -m densetransformer.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_run4_vitl_w24_concat_davpt_g2" --pretrained_path "$VITL" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64 --dense_mix concat --window 24 --conv_dim 16 --dropout_adapter .3 --patch_embed_strategy center_weighted --patch_rgb_reduce sum --pos_embed_strategy original --prompt_mode davpt --num_prompts 3 --guided_prompts 3 --use_prompt_ml --ml_beta .05 --ml_lambda .05 --ml_pool mean --ml_layers last3 --task_grad_to_prompt on --last_prompt_to_head on)
run5=("$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_run5_3dino_head_only" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode none --prompt_mode none)
run6=("$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_run6_3dino_davpt_only_g2" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode none --prompt_mode davpt --num_prompts 3 --guided_prompts 3 --use_prompt_ml --ml_beta .05 --ml_lambda .05 --ml_pool mean --ml_last_n 3 --task_grad_to_prompt on --prompt_head_mode concat)

log "MASTER START pid=$$; queue=run1,run4,run5,run6 then Phase-1 generator dependency"
run_one phase1_run1_vitb_gaussian_concat_davpt_g2 "${run1[@]}"
run_one phase1_run4_vitl_w24_concat_davpt_g2 "${run4[@]}"
run_one phase1_run5_3dino_head_only "${run5[@]}"
run_one phase1_run6_3dino_davpt_only_g2 "${run6[@]}"
log "WAITING generator Phase-1 nodes 7/8/10: implementation/preflight dependency; master remains alive"
while [[ ! -s "$OUT/generator_phase1_ready" ]]; do sleep 60; done
log "generator dependency marker found; extension launcher must now be installed"
exec "$CODE/run_phase1_generator_extension.sh" --resume-master "$OUT"

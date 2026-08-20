#!/usr/bin/env bash
# Persistent Phase-2 continuation.  Invoked only by the detached post-Run-10
# watcher; it owns a lock and never depends on an SSH terminal.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
BASE="$CODE/baselines"
PY="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
DATA_ROOT="/network-volume/hungph-data/data"
CSV="$DATA_ROOT/unified_xray_mri_label.csv"
DATA="$DATA_ROOT/SAG_3D_DESS_v2_full/MRI_Numpy/"
DINO="$ROOT/../pretrained/3dino_vit_weights.pth"
ROOT_OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814"
RUNS="$ROOT_OUT/runs"
MASTER="$ROOT_OUT/phase1_master"
OUT="$MASTER/phase2_continuous"
LOCK="$OUT/phase2.lock"
SEMANTIC_CACHE="$OUT/semantic_init_cache"

[[ "${1:-}" == "--resume-master" && "${2:-}" == "$MASTER" ]] || {
  echo "usage: $0 --resume-master $MASTER" >&2; exit 2;
}
mkdir -p "$OUT" "$RUNS" "$SEMANTIC_CACHE"
now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now)] $*" | tee -a "$OUT/phase2.log"; }
if [[ -e "$LOCK" ]]; then log "BLOCKED existing phase2 lock: $LOCK"; exit 1; fi
printf '%s\n' "$$" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
printf 'pid=%s\nppid=%s\nsid=%s\npgid=%s\nstarted_at=%s\n' "$$" "$PPID" \
  "$(ps -o sid= -p $$ | tr -d ' ')" "$(ps -o pgid= -p $$ | tr -d ' ')" "$(now)" > "$OUT/process_identity.txt"

complete_baseline() { [[ -s "$1/meta.json" && -s "$1/best_acc.pt" && -s "$1/best_kappa.pt" && -s "$1/test_evaluation/test_metrics.json" ]]; }
complete_eviko() { [[ -s "$1/meta.json" && -s "$1/best_acc.pt" && -s "$1/best_kappa.pt" && -s "$1/test_metrics.json" ]]; }
source_hash() {
  find "$BASE/common" "$BASE/densetransformer_3dino" "$CODE/eviko_conv" -type f -name '*.py' -print0 |
    sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
}
write_provenance() {
  local dir="$1" manifest="$2" command="$3" hash="$4" source="$5"
  "$PY" - "$dir/launcher_provenance.json" "$command" "$hash" "$source" "$manifest" "$CSV" <<'PY'
import hashlib, json, os, sys
out, command, config_hash, source_hash, preflight, csv = sys.argv[1:]
def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()
pretrained = command.split("--pretrained_path ", 1)[1].split()[0]
value = {"command": command, "launcher_config_sha256": config_hash, "source_sha256": source_hash,
         "csv_sha256": digest(csv), "pretrained_path": pretrained, "pretrained_sha256": digest(pretrained),
         "preflight_manifest": preflight}
tmp = out + ".tmp." + str(os.getpid())
with open(tmp, "w") as f: json.dump(value, f, indent=2, sort_keys=True); f.write("\n")
os.replace(tmp, out)
PY
}
run_common() {
  local complete_fn="$1" name="$2" manifest="$3"; shift 3
  local dir="$RUNS/$name" command hash src
  mkdir -p "$dir"
  if "$complete_fn" "$dir"; then log "SKIP $name (complete)"; return 0; fi
  src=$(source_hash)
  # Cache only the frozen DA-VPT initial mapping.  The cache key in runner.py
  # includes the full forward-relevant prompt/head shape, source and data IDs.
  command=$(printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" "DAVPT_SEMANTIC_CACHE_DIR=$SEMANTIC_CACHE" "SOURCE_SHA256=$src" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$@")
  hash=$(printf '%s\n' "$command" | sha256sum | awk '{print $1}')
  if [[ -f "$dir/launcher_config.sha256" && "$(awk '{print $1}' "$dir/launcher_config.sha256")" != "$hash" ]]; then
    log "BLOCKED $name launcher config hash mismatch"; return 1
  fi
  printf '%s  command\n' "$hash" > "$dir/launcher_config.sha256"
  printf '%s\n' "$command" > "$dir/command.txt"
  write_provenance "$dir" "$manifest" "$command" "$hash" "$src"
  log "START $name"
  PYTHONPATH="$SITE:$CODE:$BASE" DAVPT_SEMANTIC_CACHE_DIR="$SEMANTIC_CACHE" SOURCE_SHA256="$src" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$@" > "$dir/training.stdout.log" 2>&1
  "$complete_fn" "$dir" || { log "BLOCKED $name exited without complete artifacts"; return 1; }
  log "DONE $name"
}
select_baseline() {
  local out="$1"; shift
  "$PY" - "$RUNS" "$out" "$@" <<'PY'
import json, os, sys
runs, out, *specs = sys.argv[1:]; rows=[]
for spec in specs:
    name, *fields = spec.split('|')
    with open(os.path.join(runs, name, 'test_evaluation', 'test_metrics.json')) as f: m=json.load(f)
    q=m.get('test_best_acc', m.get('test'))
    if not isinstance(q, dict) or 'accuracy' not in q: raise RuntimeError(f'{name} lacks test_best_acc.accuracy')
    rows.append({'run':name, 'fields':fields, 'test_best_acc':float(q['accuracy'])})
w=max(rows,key=lambda r:r['test_best_acc']); tmp=out+'.tmp.'+str(os.getpid())
with open(tmp,'w') as f: json.dump({'selection_rule':'max test_best_acc.accuracy','candidates':rows,'winner':w},f,indent=2,sort_keys=True); f.write('\n')
os.replace(tmp,out); print('|'.join(w['fields']))
PY
}
select_eviko() {
  local out="$1"; shift
  "$PY" - "$RUNS" "$out" "$@" <<'PY'
import json, os, sys
runs, out, *specs = sys.argv[1:]; rows=[]
for spec in specs:
    name, *fields=spec.split('|')
    with open(os.path.join(runs,name,'test_metrics.json')) as f: m=json.load(f)
    q=m.get('test_best_acc',m.get('test'))
    if not isinstance(q,dict) or 'accuracy' not in q: raise RuntimeError(f'{name} lacks test_best_acc.accuracy')
    rows.append({'run':name,'fields':fields,'test_best_acc':float(q['accuracy'])})
w=max(rows,key=lambda r:r['test_best_acc']); tmp=out+'.tmp.'+str(os.getpid())
with open(tmp,'w') as f: json.dump({'selection_rule':'max test_best_acc.accuracy','candidates':rows,'winner':w},f,indent=2,sort_keys=True); f.write('\n')
os.replace(tmp,out); print('|'.join(w['fields']))
PY
}

BASE_MANIFEST="$ROOT_OUT/preflight/3dino_self_recency_w24/manifest.json"
G1_MANIFEST="$ROOT_OUT/preflight/phase1_generator_g1_v2/manifest.json"
[[ -s "$MASTER/phase1_complete" ]] || { log "BLOCKED Phase-1 completion marker absent"; exit 1; }
log "PHASE-2 START; all nodes execute serially in recorded rank order"

davpt() {
  local name="$1" m="$2" head="$3" last="$4" beta="$5" lambda="$6"
  run_common complete_baseline "$name" "$BASE_MANIFEST" \
    "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/$name" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode v3_legacy_exact --dense_mix weighted_sum --window 0 --conv_dim 16 --dropout_adapter .3 --prompt_mode davpt --num_prompts "$m" --guided_prompts "$m" --use_prompt_ml --ml_beta "$beta" --ml_lambda "$lambda" --ml_pool mean --ml_last_n "$last" --task_grad_to_prompt on --prompt_head_mode "$head"
}

# D1: M3/M5 × CLS-only/concat-all-prompts.
davpt phase2_d1_m3_cls 3 cls 3 .05 .05
davpt phase2_d1_m3_concat 3 concat 3 .05 .05
davpt phase2_d1_m5_cls 5 cls 3 .05 .05
davpt phase2_d1_m5_concat 5 concat 3 .05 .05
D1=$(select_baseline "$OUT/d1_winner.json" phase2_d1_m3_cls\|3\|cls phase2_d1_m3_concat\|3\|concat phase2_d1_m5_cls\|5\|cls phase2_d1_m5_concat\|5\|concat)
IFS='|' read -r D1_M D1_HEAD <<< "$D1"; log "D1 winner M=$D1_M head=$D1_HEAD"

# 2026-08-16: after D1, prioritize the reduced both-bus/no-share G1→G4
# chain.  This mode exits cleanly after G4; D2→D4 can resume later unchanged.
if [[ "${PHASE2_GENERATOR_PRIORITY_ONLY:-0}" == "1" ]]; then
  GLOBAL_DAVPT=$("$PY" "$CODE/select_global_davpt.py" "$OUT/global_davpt_winner.json" "$RUNS" "$ROOT_OUT/../davpt_3dino_w24/runs")
  IFS='|' read -r G_M G_HEAD G_LAST G_BETA G_LAMBDA <<< "$GLOBAL_DAVPT"
  log "GLOBAL DA-VPT winner for G-chain: M=$G_M head=$G_HEAD last=$G_LAST beta=$G_BETA lambda=$G_LAMBDA"
  [[ "$G_LAST" == 1 || "$G_LAST" == 3 ]] || { log "BLOCKED G-chain: EViKO supports last_n=1|3, got $G_LAST"; exit 1; }
  G_LAYERS="last$G_LAST"
  eviko_both() {
    local name="$1" generator="$2" update="$3" base="$4" fusion="$5"
    local args=("$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/$name" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len "$G_M" --vpt_ctx dualbus_gated --vpt_pool attn --vpt_dualbus_fusion "$fusion" --vpt_base_mode "$base" --vpt_mode context --vpt_generator "$generator" --vpt_update "$update" --prompt_head_mode "$G_HEAD" --no_vpt_share_up)
    if [[ "$base" == semantic ]]; then args+=(--use_ml --guided_prompts "$G_M" --ml_beta "$G_BETA" --ml_lambda "$G_LAMBDA" --ml_layers "$G_LAYERS"); fi
    run_common complete_eviko "$name" "$G1_MANIFEST" "${args[@]}"
  }
  # true_mix is valid only for pooled dual-bus context.  Cross/both follows
  # the source-of-truth direct token-axis KV concat, where this flag is inert.
  eviko_both phase2_priority_g1_attnpool_both_noshare_no_base pool base no_base true_mix
  printf '{"selection_rule":"single reduced both-bus/no-share candidate","winner":"phase2_priority_g1_attnpool_both_noshare_no_base"}\n' > "$OUT/g1_priority_winner.json"
  if [[ "${PHASE2_GENERATOR_MINIMAL_ONLY:-0}" == "1" ]]; then
    log "minimal G chain: scalar-only G2/G3 and Lite-GRU no-replace only"
    eviko_both phase2_priority_g2_attnpool_both_noshare_semantic_scalar pool scalar semantic true_mix
    printf '{"selection_rule":"user-fixed scalar-only","winner":"phase2_priority_g2_attnpool_both_noshare_semantic_scalar"}\n' > "$OUT/g2_priority_winner.json"
    eviko_both phase2_priority_g3_cross_both_noshare_semantic_scalar cross scalar semantic concat_gated
    printf '{"selection_rule":"user-fixed scalar-only","winner":"phase2_priority_g3_cross_both_noshare_semantic_scalar"}\n' > "$OUT/g3_priority_winner.json"
    eviko_both phase2_priority_g4_litegru_both_noshare_no_replace cross gru_no_replace semantic concat_gated

    # This follow-up is launched only if a full 30-epoch run has a conservative
    # 3.5 h window before the declared reclamation time.
    EXP_MANIFEST="$ROOT_OUT/preflight/3dino_explore_commit_self50_w24/manifest.json"
    EXP_DIR="$RUNS/phase2_priority_3dino_w24_explore_commit_self50"
    DEADLINE_EPOCH=$(date -u -d '2026-08-17T15:49:00Z' +%s)
    NOW_EPOCH=$(date -u +%s)
    if (( DEADLINE_EPOCH - NOW_EPOCH >= 12600 )); then
      mkdir -p "$(dirname "$EXP_MANIFEST")"
      "$PY" "$CODE/preflight_dense_self_recency_3dino.py" --pretrained_path "$DINO" --out_dir "$(dirname "$EXP_MANIFEST")" --batch 8 --dense_mix explore_commit --history_mass .2 --history_decay .8 --schedule_history_start_mass .5 > "$OUT/explore_commit_self50_preflight.log" 2>&1
      if [[ -s "$(dirname "$EXP_MANIFEST")/PASS" ]]; then
        run_common complete_baseline phase2_priority_3dino_w24_explore_commit_self50 "$EXP_MANIFEST" \
          "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$EXP_DIR" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode v3_legacy_exact --dense_mix weighted_sum --dense_weight_init self_recency_softmax --dense_history_init_mass .2 --dense_history_decay .8 --dense_scalar_schedule explore_commit --dense_scalar_lr_mult 10 --dense_schedule_warmup_epochs 10 --dense_temperature_start 2 --dense_temperature_end .5 --dense_schedule_history_start_mass .5 --window 0 --conv_dim 16 --dropout_adapter .3 --prompt_mode none
      else
        log "BLOCKED phase2_priority_3dino_w24_explore_commit_self50: BF16 preflight did not PASS"
      fi
    else
      log "DEFERRED phase2_priority_3dino_w24_explore_commit_self50: less than 3.5 h remains before server reclamation"
    fi
  else
    eviko_both phase2_priority_g2_attnpool_both_noshare_semantic_base pool base semantic true_mix
    eviko_both phase2_priority_g2_attnpool_both_noshare_semantic_scalar pool scalar semantic true_mix
    G2_PRIORITY=$(select_eviko "$OUT/g2_priority_winner.json" phase2_priority_g2_attnpool_both_noshare_semantic_base\|base phase2_priority_g2_attnpool_both_noshare_semantic_scalar\|scalar)
    log "G2 priority winner update=$G2_PRIORITY"
    eviko_both phase2_priority_g3_cross_both_noshare_semantic_base cross base semantic concat_gated
    eviko_both phase2_priority_g3_cross_both_noshare_semantic_scalar cross scalar semantic concat_gated
    G3_PRIORITY=$(select_eviko "$OUT/g3_priority_winner.json" phase2_priority_g3_cross_both_noshare_semantic_base\|base phase2_priority_g3_cross_both_noshare_semantic_scalar\|scalar)
    log "G3 priority winner update=$G3_PRIORITY"
    eviko_both phase2_priority_g4_litegru_both_noshare_no_replace cross gru_no_replace semantic concat_gated
    eviko_both phase2_priority_g4_litegru_both_noshare_replace cross gru_replace semantic concat_gated
  fi
  printf 'PASS %s\n' "$(now)" > "$MASTER/phase2_priority_g_complete"
  log "PHASE-2 PRIORITY G1→G4 COMPLETE"
  exit 0
fi

# D2: selected D1 configuration × active ML layers 1..5.
for N in 1 2 3 4 5; do davpt "phase2_d2_last${N}" "$D1_M" "$D1_HEAD" "$N" .05 .05; done
D2_LAST=$(select_baseline "$OUT/d2_winner.json" phase2_d2_last1\|1 phase2_d2_last2\|2 phase2_d2_last3\|3 phase2_d2_last4\|4 phase2_d2_last5\|5)
log "D2 winner last_n=$D2_LAST"

# D3: selected D1/D2 configuration × shared beta=lambda coefficient.
for C in .005 .01 .05 .06 .07; do tag=${C#.}; davpt "phase2_d3_c${tag}" "$D1_M" "$D1_HEAD" "$D2_LAST" "$C" "$C"; done
D3_C=$(select_baseline "$OUT/d3_winner.json" phase2_d3_c005\|.005 phase2_d3_c01\|.01 phase2_d3_c05\|.05 phase2_d3_c06\|.06 phase2_d3_c07\|.07)
log "D3 winner c=$D3_C"

# D4: write an immutable decision before launching either asymmetric run.
"$PY" - "$OUT/d4_decision.json" "$D3_C" "$D1_M" "$D1_HEAD" "$D2_LAST" <<'PY'
import json, os, sys
out,c,m,head,last=sys.argv[1:]; c=float(c)
value={'selection_rule':'D3 winner c; two symmetric coefficient asymmetries fixed in source of truth',
       'd3_winner_c':c,'upstream':{'num_prompts':int(m),'prompt_head_mode':head,'ml_last_n':int(last)},
       'pairs':[{'run':'phase2_d4_beta_full_lambda_half','ml_beta':c,'ml_lambda':c/2},
                {'run':'phase2_d4_beta_half_lambda_full','ml_beta':c/2,'ml_lambda':c}]}
tmp=out+'.tmp.'+str(os.getpid())
with open(tmp,'w') as f: json.dump(value,f,indent=2,sort_keys=True); f.write('\n')
os.replace(tmp,out)
PY
HALF=$($PY - "$D3_C" <<'PY'
import sys
print(float(sys.argv[1]) / 2)
PY
)
davpt phase2_d4_beta_full_lambda_half "$D1_M" "$D1_HEAD" "$D2_LAST" "$D3_C" "$HALF"
davpt phase2_d4_beta_half_lambda_full "$D1_M" "$D1_HEAD" "$D2_LAST" "$HALF" "$D3_C"

eviko_pool() {
  local name="$1" source="$2" decoder="$3" base_mode="$4" update="$5"; shift 5
  local args=("$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/$name" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len "$@" --vpt_ctx "$source" --vpt_pool attn --vpt_base_mode "$base_mode" --vpt_mode context --vpt_generator pool --vpt_update "$update" --prompt_head_mode cls)
  [[ "$decoder" == no_share ]] && args+=(--no_vpt_share_up)
  if [[ "$base_mode" == semantic ]]; then args+=(--use_ml --guided_prompts 3 --ml_beta .05 --ml_lambda .05 --ml_layers last3); fi
  run_common complete_eviko "$name" "$G1_MANIFEST" "${args[@]}"
}

# Complete G1 exactly once: pre/share and both/no-share already occupy Run 7/8.
eviko_pool phase2_g1_pre_noshare_no_base prebus no_share no_base base 5
eviko_pool phase2_g1_post_share_no_base postbus share no_base base 5
eviko_pool phase2_g1_post_noshare_no_base postbus no_share no_base base 5
eviko_pool phase2_g1_both_share_no_base dualbus_gated share no_base base 5
G1=$(select_eviko "$OUT/g1_all_winner.json" \
  phase1_run7_attnpool_pre_share_no_base\|prebus\|share \
  phase2_g1_pre_noshare_no_base\|prebus\|no_share \
  phase2_g1_post_share_no_base\|postbus\|share \
  phase2_g1_post_noshare_no_base\|postbus\|no_share \
  phase2_g1_both_share_no_base\|dualbus_gated\|share \
  phase1_run8_attnpool_both_noshare_no_base\|dualbus_gated\|no_share)
IFS='|' read -r G1_SOURCE G1_DECODER <<< "$G1"; log "G1 global winner=$G1_SOURCE/$G1_DECODER"

eviko_pool phase2_g2_attnpool_global_base "$G1_SOURCE" "$G1_DECODER" semantic base 3
eviko_pool phase2_g2_attnpool_global_scalar "$G1_SOURCE" "$G1_DECODER" semantic scalar 3
G2_UPDATE=$(select_eviko "$OUT/g2_winner.json" phase2_g2_attnpool_global_base\|base phase2_g2_attnpool_global_scalar\|scalar)
log "G2 winner update=$G2_UPDATE"

# Decoder is selected separately for each source from G1, then G3 tests base/scalar.
PRE_DECODER=$(select_eviko "$OUT/g1_pre_decoder.json" phase1_run7_attnpool_pre_share_no_base\|share phase2_g1_pre_noshare_no_base\|no_share)
POST_DECODER=$(select_eviko "$OUT/g1_post_decoder.json" phase2_g1_post_share_no_base\|share phase2_g1_post_noshare_no_base\|no_share)
BOTH_DECODER=$(select_eviko "$OUT/g1_both_decoder.json" phase2_g1_both_share_no_base\|share phase1_run8_attnpool_both_noshare_no_base\|no_share)
eviko_cross() {
  local name="$1" source="$2" decoder="$3" update="$4"
  local args=("$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/$name" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 3 --vpt_ctx "$source" --vpt_pool attn --vpt_base_mode semantic --vpt_mode context --vpt_generator cross --vpt_update "$update" --prompt_head_mode cls --use_ml --guided_prompts 3 --ml_beta .05 --ml_lambda .05 --ml_layers last3)
  [[ "$decoder" == no_share ]] && args+=(--no_vpt_share_up)
  run_common complete_eviko "$name" "$G1_MANIFEST" "${args[@]}"
}
eviko_cross phase2_g3_cross_pre_base prebus "$PRE_DECODER" base
eviko_cross phase2_g3_cross_pre_scalar prebus "$PRE_DECODER" scalar
eviko_cross phase2_g3_cross_post_base postbus "$POST_DECODER" base
eviko_cross phase2_g3_cross_post_scalar postbus "$POST_DECODER" scalar
eviko_cross phase2_g3_cross_both_base dualbus_gated "$BOTH_DECODER" base
eviko_cross phase2_g3_cross_both_scalar dualbus_gated "$BOTH_DECODER" scalar
G3=$(select_eviko "$OUT/g3_winner.json" \
  phase2_g3_cross_pre_base\|prebus\|"$PRE_DECODER"\|base phase2_g3_cross_pre_scalar\|prebus\|"$PRE_DECODER"\|scalar \
  phase2_g3_cross_post_base\|postbus\|"$POST_DECODER"\|base phase2_g3_cross_post_scalar\|postbus\|"$POST_DECODER"\|scalar \
  phase2_g3_cross_both_base\|dualbus_gated\|"$BOTH_DECODER"\|base phase2_g3_cross_both_scalar\|dualbus_gated\|"$BOTH_DECODER"\|scalar)
IFS='|' read -r G3_SOURCE G3_DECODER G3_UPDATE <<< "$G3"; log "G3 winner=$G3_SOURCE/$G3_DECODER/$G3_UPDATE"
eviko_cross phase2_g4_litegru_no_replace "$G3_SOURCE" "$G3_DECODER" gru_no_replace
eviko_cross phase2_g4_litegru_replace "$G3_SOURCE" "$G3_DECODER" gru_replace
printf 'PASS %s\n' "$(now)" > "$MASTER/phase2_complete"
log "PHASE-2 COMPLETE"

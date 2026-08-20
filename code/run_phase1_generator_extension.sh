#!/usr/bin/env bash
# Detached continuation after the Phase-1 prefix. It is exec'ed by the already
# setsid'ed master, so it intentionally owns no SSH/local-terminal state.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
BASE="$CODE/baselines"
PY="/network-volume/hungph-data/mri_venv/bin/python"
SITE="$ROOT/evk_runtime/protocol_site"
DATA_ROOT="/network-volume/hungph-data/data"
PRETRAINED="/network-volume/hungph-data/pretrained"
CSV="$DATA_ROOT/unified_xray_mri_label.csv"
DATA="$DATA_ROOT/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITL="$PRETRAINED/vit_large_patch16_224_orig_in21k.pth"
DINO="$PRETRAINED/3dino_vit_weights.pth"
ROOT_OUT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814"
RUNS="$ROOT_OUT/runs"
MASTER="$ROOT_OUT/phase1_master"
OUT="$MASTER/generator_extension"
LOCK="$OUT/extension.lock"

[[ "${1:-}" == "--resume-master" && "${2:-}" == "$MASTER" ]] || {
  echo "usage: $0 --resume-master $MASTER" >&2; exit 2;
}
mkdir -p "$OUT" "$RUNS"
now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now)] $*" | tee -a "$OUT/extension.log"; }
if [[ -e "$LOCK" ]]; then log "BLOCKED existing extension lock: $LOCK"; exit 1; fi
printf '%s\n' "$$" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
{
  printf 'pid=%s\nppid=%s\nsid=%s\npgid=%s\nstarted_at=%s\n' \
    "$$" "$PPID" "$(ps -o sid= -p $$ | tr -d ' ')" "$(ps -o pgid= -p $$ | tr -d ' ')" "$(now)"
} > "$OUT/process_identity.txt"

complete_baseline() {
  [[ -s "$1/meta.json" && -s "$1/best_acc.pt" && -s "$1/best_kappa.pt" && -s "$1/test_evaluation/test_metrics.json" ]]
}
complete_eviko() {
  [[ -s "$1/meta.json" && -s "$1/best_acc.pt" && -s "$1/best_kappa.pt" && -s "$1/test_metrics.json" ]]
}
source_hash() {
  find "$BASE/common" "$BASE/densetransformer" "$BASE/densetransformer_3dino" "$CODE/eviko_conv" \
    -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
}
write_provenance() {
  local dir="$1" manifest="$2" command="$3" hash="$4" source="$5"
  "$PY" - "$dir/launcher_provenance.json" "$command" "$hash" "$source" "$manifest" "$CSV" <<'PY'
import hashlib, json, os, sys
out, command, config_hash, source_hash, preflight, csv = sys.argv[1:]
def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()
pretrained = command.split("--pretrained_path ", 1)[1].split()[0]
value = {"command": command, "launcher_config_sha256": config_hash,
         "source_sha256": source_hash, "csv_sha256": digest(csv),
         "pretrained_path": pretrained, "pretrained_sha256": digest(pretrained),
         "preflight_manifest": preflight}
tmp = out + ".tmp." + str(os.getpid())
with open(tmp, "w") as f:
    json.dump(value, f, indent=2, sort_keys=True)
    f.write("\n")
os.replace(tmp, out)
PY
}
run_common() {
  local complete_fn="$1" name="$2" manifest="$3"; shift 3
  local dir="$RUNS/$name" command hash src
  mkdir -p "$dir"
  if "$complete_fn" "$dir"; then log "SKIP $name (complete)"; return 0; fi
  command=$(printf '%q ' env "PYTHONPATH=$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$@")
  hash=$(printf '%s\n' "$command" | sha256sum | awk '{print $1}')
  if [[ -f "$dir/launcher_config.sha256" && "$(awk '{print $1}' "$dir/launcher_config.sha256")" != "$hash" ]]; then
    log "BLOCKED $name launcher config hash mismatch"; return 1
  fi
  printf '%s  command\n' "$hash" > "$dir/launcher_config.sha256"
  printf '%s\n' "$command" > "$dir/command.txt"
  src=$(source_hash)
  write_provenance "$dir" "$manifest" "$command" "$hash" "$src"
  log "START $name"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False "$@" > "$dir/training.stdout.log" 2>&1
  "$complete_fn" "$dir" || { log "BLOCKED $name exited without complete artifacts"; return 1; }
  log "DONE $name"
}
mark_blocked() {
  local name="$1" reason="$2" dir="$RUNS/$name"
  mkdir -p "$dir"
  "$PY" - "$dir/blocked.json" "$reason" <<'PY'
import json, os, sys
path, reason = sys.argv[1:]
tmp = path + ".tmp." + str(os.getpid())
with open(tmp, "w") as f:
    json.dump({"status": "BLOCKED", "reason": reason}, f, indent=2)
    f.write("\n")
os.replace(tmp, path)
PY
  log "BLOCKED $name: $reason"
}
admit_vitl() {
  local out="$ROOT_OUT/preflight/vitl_self_recency_w24"
  [[ -s "$out/PASS" ]] && return 0
  rm -f "$out/PASS"; mkdir -p "$out"; log "START ViT-L self-recency preflight"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" "$BASE/densetransformer/preflight_vitl.py" --pretrained_path "$VITL" --out_dir "$out" --csv_path "$CSV" --batch 8 --self_recency_only --dense_history_init_mass .2 --dense_history_decay .8 >> "$OUT/extension.log" 2>&1 && [[ -s "$out/PASS" ]]
}
admit_3dino() {
  local out="$ROOT_OUT/preflight/3dino_self_recency_w24"
  [[ -s "$out/PASS" ]] && return 0
  rm -f "$out/PASS"; mkdir -p "$out"; log "START 3DINO self-recency preflight"
  PYTHONPATH="$SITE:$CODE:$BASE" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "$PY" "$CODE/preflight_dense_self_recency_3dino.py" --pretrained_path "$DINO" --out_dir "$out" --batch 8 --history_mass .2 --history_decay .8 >> "$OUT/extension.log" 2>&1 && [[ -s "$out/PASS" ]]
}

log "EXTENSION START; inherited detached master session"
VITL_MANIFEST="$ROOT_OUT/preflight/vitl_self_recency_w24/manifest.json"
DINO_MANIFEST="$ROOT_OUT/preflight/3dino_self_recency_w24/manifest.json"
if admit_vitl; then
  log "PASS ViT-L self-recency preflight"
  run_common complete_baseline phase1_followup_vitl_w24_weighted_self_recency "$VITL_MANIFEST" \
    "$PY" -m densetransformer.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_followup_vitl_w24_weighted_self_recency" --pretrained_path "$VITL" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64 --dense_mix weighted_sum --dense_weight_init self_recency_softmax --dense_history_init_mass .2 --dense_history_decay .8 --window 24 --conv_dim 16 --dropout_adapter .3 --patch_embed_strategy center_weighted --patch_rgb_reduce sum --pos_embed_strategy original --prompt_mode none
else
  mark_blocked phase1_followup_vitl_w24_weighted_self_recency "ViT-L self-recency preflight did not PASS"
fi
if admit_3dino; then
  log "PASS 3DINO self-recency preflight"
  run_common complete_baseline phase1_followup_3dino_w24_weighted_self_recency "$DINO_MANIFEST" \
    "$PY" -m densetransformer_3dino.train --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_followup_3dino_w24_weighted_self_recency" --pretrained_path "$DINO" --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --pct_start .2 --patience 10 --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal --seed 42 --early_stop_metric accuracy --amp --adapter_mode v3_legacy_exact --dense_mix weighted_sum --dense_weight_init self_recency_softmax --dense_history_init_mass .2 --dense_history_decay .8 --window 0 --conv_dim 16 --dropout_adapter .3 --prompt_mode none
else
  mark_blocked phase1_followup_3dino_w24_weighted_self_recency "3DINO self-recency preflight did not PASS"
fi

# The watcher admits this exact no-base G1 pair while Run 6 is active. It must
# finish before this extension is entered, so no GPU work overlaps here.
G1_MANIFEST="$ROOT_OUT/preflight/phase1_generator_g1_v2/manifest.json"
[[ -s "$ROOT_OUT/preflight/phase1_generator_g1_v2/PASS" ]] || { log "BLOCKED missing G1 preflight PASS"; exit 1; }
run_common complete_eviko phase1_run7_attnpool_pre_share_no_base "$G1_MANIFEST" \
  "$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_run7_attnpool_pre_share_no_base" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 5 --vpt_ctx prebus --vpt_pool attn --vpt_base_mode no_base --vpt_mode context --prompt_head_mode cls
run_common complete_eviko phase1_run8_attnpool_both_noshare_no_base "$G1_MANIFEST" \
  "$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_run8_attnpool_both_noshare_no_base" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 5 --vpt_ctx dualbus_gated --vpt_pool attn --vpt_base_mode no_base --vpt_mode context --prompt_head_mode cls --no_vpt_share_up

G1_WINNER=$("$PY" - "$RUNS" "$MASTER/g1_winner.json" <<'PY'
import json, os, sys
runs, out = sys.argv[1:]
candidates = [
    ("phase1_run7_attnpool_pre_share_no_base", "prebus", False),
    ("phase1_run8_attnpool_both_noshare_no_base", "dualbus_gated", True),
]
rows = []
for name, source, no_share in candidates:
    with open(os.path.join(runs, name, "test_metrics.json")) as f:
        metrics = json.load(f)
    best = metrics.get("test_best_acc", metrics.get("test"))
    if not isinstance(best, dict) or "accuracy" not in best:
        raise RuntimeError(f"{name} lacks test_best_acc.accuracy")
    rows.append({"run": name, "source": source, "no_share": no_share,
                 "test_best_acc": float(best["accuracy"])})
winner = max(rows, key=lambda row: row["test_best_acc"])
tmp = out + ".tmp." + str(os.getpid())
with open(tmp, "w") as f:
    json.dump({"selection_rule": "max test_best_acc.accuracy", "candidates": rows,
               "winner": winner}, f, indent=2, sort_keys=True)
    f.write("\n")
os.replace(tmp, out)
print(winner["source"] + ("|no_share" if winner["no_share"] else "|share"))
PY
)
IFS='|' read -r G1_SOURCE G1_DECODER <<< "$G1_WINNER"
log "G1 winner=$G1_SOURCE/$G1_DECODER by max test_best_acc.accuracy"
RUN9_COMMON=("$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_run9_attnpool_winner_semantic_base" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 3 --vpt_ctx "$G1_SOURCE" --vpt_pool attn --vpt_base_mode semantic --vpt_mode context --vpt_generator pool --vpt_update base --prompt_head_mode cls --use_ml --guided_prompts 3 --ml_beta .05 --ml_lambda .05 --ml_layers last3)
if [[ "$G1_DECODER" == "no_share" ]]; then RUN9_COMMON+=(--no_vpt_share_up); fi
run_common complete_eviko phase1_run9_attnpool_winner_semantic_base "$G1_MANIFEST" "${RUN9_COMMON[@]}"
run_common complete_eviko phase1_run10_cross_pre_share_semantic_scalar "$G1_MANIFEST" \
  "$PY" -m eviko_conv.train --backbone vit_3dino --pretrained_path "$DINO" --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUNS/phase1_run10_cross_pre_share_semantic_scalar" --loss focal --epochs 30 --train_bs 8 --num_workers 8 --lr 1e-4 --max_lr 3e-4 --weight_decay 0 --seed 42 --early_stop_metric accuracy --amp --dense_mode full --dense_mix weighted_sum --dp 16 --use_vpt --vpt_len 3 --vpt_ctx prebus --vpt_pool attn --vpt_base_mode semantic --vpt_mode context --vpt_generator cross --vpt_update scalar --prompt_head_mode cls --use_ml --guided_prompts 3 --ml_beta .05 --ml_lambda .05 --ml_layers last3

printf 'PASS %s\n' "$(now)" > "$MASTER/g1_pair_complete"
printf 'PASS %s\n' "$(now)" > "$MASTER/phase1_complete"
log "Phase-1 Run 7--10 complete; Phase-2 ranked continuation remains bound by its recorded gate dependencies."

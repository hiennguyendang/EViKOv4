#!/usr/bin/env bash
# Phase 1 runs 2/3: audited ImageNet-21k ViT-L + exact DenseTransformer-v3 adapter.
# The B8 runs are sequential: preflight measured ~26 GB each on a 39.4-GB MIG slice.
set -euo pipefail

ROOT="/network-volume/hungph-data/evk"
CODE="$ROOT/code"
BASELINES="$CODE/baselines"
PYTHON="/network-volume/hungph-data/mri_venv/bin/python"
SITE="/network-volume/hungph-data/evk_runtime/protocol_site"
CSV="/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA="/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"
VITL="/network-volume/hungph-data/pretrained/vit_large_patch16_224_orig_in21k.pth"
PROTOCOL_ROOT="$ROOT/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42"
OUT="$PROTOCOL_ROOT/phase1_phase2_20260814"
RUNS="$OUT/runs"
PREFLIGHT="$OUT/preflight/vitl_orig_in21k_w24"
MANIFEST="$PREFLIGHT/manifest.json"
PASS_MARKER="$PREFLIGHT/PASS"
MASTER_PID="$OUT/vitl_backbone_pair.master.pid"
LOCK_FILE="$OUT/vitl_backbone_pair.master.lock"
MODE="plan"

usage() {
  cat <<'EOF'
Usage: bash code/run_phase1_vitl_backbone_pair.sh [--plan|--execute]

  --plan     Validate the preflight and write planned commands; never trains.
  --execute  Run weighted-sum then concat, both fresh from epoch 1 at B8.
EOF
}

while (($#)); do
  case "$1" in
    --plan) MODE="plan" ;;
    --execute) MODE="execute" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

mkdir -p "$OUT" "$RUNS"
utc_now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(utc_now)] $*"; }

shell_join() {
  local value output=""
  for value in "$@"; do
    printf -v value '%q' "$value"
    output+="${output:+ }$value"
  done
  printf '%s\n' "$output"
}

verify_preflight() {
  [[ -x "$PYTHON" ]] || { echo "missing Python: $PYTHON" >&2; return 1; }
  [[ -f "$VITL" && -f "$CSV" && -d "$DATA" ]] || {
    echo "missing required checkpoint/data input" >&2; return 1;
  }
  [[ -s "$PASS_MARKER" && -s "$MANIFEST" ]] || {
    echo "missing required PASS preflight: $PREFLIGHT" >&2; return 1;
  }
  PYTHONPATH="$SITE:$CODE:$BASELINES" "$PYTHON" - "$MANIFEST" "$VITL" <<'PY'
import hashlib
import json
import sys

manifest_path, checkpoint_path = sys.argv[1:]
with open(manifest_path, encoding="utf-8") as handle:
    manifest = json.load(handle)
if manifest.get("status") != "PASS":
    raise SystemExit(f"ViT-L preflight is not PASS: {manifest.get('status')}")
expected_arch = {"dim": 1024, "depth": 24, "heads": 16, "mlp_dim": 4096, "dim_head": 64}
if manifest.get("architecture") != expected_arch:
    raise SystemExit(f"preflight architecture mismatch: {manifest.get('architecture')}")
if manifest.get("dense_window") != 24:
    raise SystemExit(f"ViT-L must use full-history W24, got {manifest.get('dense_window')}")
if manifest.get("checkpoint", {}).get("path") != checkpoint_path:
    raise SystemExit("preflight checkpoint path differs from launcher checkpoint")
digest = hashlib.sha256()
with open(checkpoint_path, "rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
if digest.hexdigest() != manifest.get("checkpoint", {}).get("sha256"):
    raise SystemExit("checkpoint SHA256 differs from passed preflight")
for variant in ("weighted_sum", "concat"):
    result = manifest.get("variants", {}).get(variant, {})
    audit = result.get("load_audit", {})
    if audit.get("backbone_random_fallback") is not False:
        raise SystemExit(f"{variant}: random fallback is not explicitly false")
    if audit.get("required_backbone_target_key_count") != audit.get("required_backbone_target_keys_loaded"):
        raise SystemExit(f"{variant}: incomplete backbone load")
    if audit.get("unexpected_keys"):
        raise SystemExit(f"{variant}: unexpected keys after load")
    if result.get("model_kwargs", {}).get("window") != 24:
        raise SystemExit(f"{variant}: preflight did not use ViT-L full-history W24")
    b8 = [row for row in result.get("bf16_dry_runs", []) if row.get("batch_size") == 8]
    if len(b8) != 1 or not all(b8[0].get(flag) for flag in (
        "finite_logits", "finite_loss", "finite_trainable_gradients"
    )):
        raise SystemExit(f"{variant}: required finite BF16 B8 dry-run missing")
for row in manifest.get("source", {}).get("files", []):
    h = hashlib.sha256()
    with open(row["path"], "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != row["sha256"]:
        raise SystemExit(f"preflight source changed after PASS: {row['path']}")
print("PASS preflight checkpoint/source/architecture/BF16 verification")
PY
}

source_hash() {
  find "$BASELINES/common" "$BASELINES/densetransformer" -type f -name '*.py' -print0 \
    | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
}

write_provenance() {
  local path="$1" command="$2" config_hash="$3"
  local source_sha csv_sha pretrain_sha
  source_sha=$(source_hash)
  csv_sha=$(sha256sum "$CSV" | awk '{print $1}')
  pretrain_sha=$(sha256sum "$VITL" | awk '{print $1}')
  PYTHONPATH="$SITE:$CODE:$BASELINES" "$PYTHON" - \
    "$path" "$command" "$config_hash" "$source_sha" "$csv_sha" "$pretrain_sha" <<'PY'
import json
import os
import sys

path, command, config_hash, source_sha, csv_sha, pretrain_sha = sys.argv[1:]
value = {
    "source_sha256": source_sha,
    "csv_path": "/network-volume/hungph-data/data/unified_xray_mri_label.csv",
    "csv_sha256": csv_sha,
    "pretrained_path": "/network-volume/hungph-data/pretrained/vit_large_patch16_224_orig_in21k.pth",
    "pretrained_sha256": pretrain_sha,
    "preflight_manifest": "/network-volume/hungph-data/evk/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/preflight/vitl_orig_in21k_w24/manifest.json",
    "launcher_config_sha256": config_hash,
    "command": command,
}
tmp = path + ".tmp." + str(os.getpid())
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(value, handle, indent=2, sort_keys=True)
    handle.write("\n")
os.replace(tmp, path)
PY
}

prepare_run() {
  local name="$1" dense_mix="$2"
  RUN_DIR="$RUNS/$name"
  mkdir -p "$RUN_DIR"
  RUN_ARGS=(
    "$PYTHON" -m densetransformer.train
    --csv_path "$CSV" --data_root "$DATA" --out_dir "$RUN_DIR"
    --pretrained_path "$VITL" --mode ordinal
    --epochs 30 --train_bs 8 --eval_bs 4 --num_workers 8
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --patience 10
    --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 --loss focal
    --seed 42 --early_stop_metric accuracy --amp
    --adapter_mode conv_only --pre_adapter_mode conv_channel --post_adapter_mode conv_spatial
    --conv_dim 16 --window 24 --dropout_adapter 0.3
    --dense_mix "$dense_mix" --dense_token_scope all
    --down_style legacy_two_stage --conv_style single --activation_style legacy --bus_tap post_dropout
    --patch_embed_strategy center_weighted --patch_rgb_reduce sum --pos_embed_strategy original
    --visual_prompt_strategy none --prompt_mode none
    --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64
  )
  local command config_hash old_hash
  command=$(shell_join env \
    "PYTHONPATH=$SITE:$CODE:$BASELINES" \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "${RUN_ARGS[@]}")
  config_hash=$(printf '%s\n' "$command" | sha256sum | awk '{print $1}')
  if [[ -f "$RUN_DIR/launcher_config.sha256" ]]; then
    old_hash=$(awk '{print $1}' "$RUN_DIR/launcher_config.sha256")
    [[ "$old_hash" == "$config_hash" ]] || {
      echo "config mismatch for existing run $name: $old_hash != $config_hash" >&2
      return 1
    }
  else
    printf '%s  command\n' "$config_hash" >"$RUN_DIR/launcher_config.sha256"
    printf '%s\n' "$command" >"$RUN_DIR/command.txt"
    write_provenance "$RUN_DIR/launcher_provenance.json" "$command" "$config_hash"
  fi
  PREPARED_COMMAND="$command"
}

is_complete() {
  local path="$1"
  [[ -s "$path/meta.json" && -s "$path/best_acc.pt" && -s "$path/best_kappa.pt" \
     && -s "$path/test_evaluation/test_metrics.json" ]]
}

run_one() {
  local name="$1" dense_mix="$2"
  prepare_run "$name" "$dense_mix"
  if is_complete "$RUN_DIR"; then
    log "SKIP $name (complete; launcher config hash matched)"
    return 0
  fi
  if pgrep -f -- "[d]ensetransformer.train.*--out_dir $RUN_DIR( |$)" >/dev/null 2>&1; then
    echo "run already owned by another process: $name" >&2
    return 1
  fi
  log "START $name dense_mix=$dense_mix train_bs=8"
  PYTHONPATH="$SITE:$CODE:$BASELINES" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    "${RUN_ARGS[@]}" >"$RUN_DIR/training.stdout.log" 2>&1
  log "DONE $name"
}

verify_preflight
prepare_run "vitl_orig_in21k_gaussian_adapter_w24_weighted_sum" "weighted_sum"
weighted_command="$PREPARED_COMMAND"
prepare_run "vitl_orig_in21k_gaussian_adapter_w24_concat" "concat"
concat_command="$PREPARED_COMMAND"
printf '%s\n%s\n' "$weighted_command" "$concat_command" >"$OUT/vitl_backbone_pair.planned_commands.txt"

if [[ "$MODE" == "plan" ]]; then
  log "PLAN ONLY: no training launched. Commands: $OUT/vitl_backbone_pair.planned_commands.txt"
  exit 0
fi

if [[ -e "$LOCK_FILE" ]]; then
  echo "master lock exists: $LOCK_FILE" >&2
  exit 1
fi
printf '%s\n' "$$" >"$LOCK_FILE"
trap 'rm -f "$LOCK_FILE"' EXIT
printf '%s\n' "$$" >"$MASTER_PID"
log "MASTER START pid=$$; sequential B8 runs required by 39.4-GB slice and preflight peaks"

run_one "vitl_orig_in21k_gaussian_adapter_w24_weighted_sum" "weighted_sum"
run_one "vitl_orig_in21k_gaussian_adapter_w24_concat" "concat"
"$PYTHON" "$CODE/update_hungph_results.py" || log "WARNING live-table updater failed; run artifacts are unchanged"
log "MASTER COMPLETE"

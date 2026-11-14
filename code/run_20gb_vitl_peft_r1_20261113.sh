#!/usr/bin/env bash
set -euo pipefail

# Serial 21-run R1 campaign: 15 native 3DINO runs followed by six ViT-L/16 runs.
# The queue never changes batch size, workers, precision, or run configuration.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVK_ROOT=${EVK_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}
EVK_PYTHON=${EVK_PYTHON:?Set EVK_PYTHON to the server's project Python}
EVK_PROTOCOL_SITE=${EVK_PROTOCOL_SITE:-}
EVK_CSV=${EVK_CSV:?Set EVK_CSV}
EVK_DATA_ROOT=${EVK_DATA_ROOT:?Set EVK_DATA_ROOT}
EVK_DINO=${EVK_DINO:?Set EVK_DINO to native 3DINO weights}
EVK_VITL=${EVK_VITL:?Set EVK_VITL to ImageNet-21k ViT-L/16 weights}
EVK_OUT_ROOT=${EVK_OUT_ROOT:-$EVK_ROOT/output/20gb_vitl_peft_r1_20261113}
EVK_VITL_PREFLIGHT_DIR=${EVK_VITL_PREFLIGHT_DIR:-$EVK_OUT_ROOT/vitl_preflight}
ACTION=${1:---dry-run}
CAMPAIGN=20gb_vitl_peft_r1_20261113
LOCK="$EVK_OUT_ROOT/.campaign.lock"
export EVK_ROOT EVK_PYTHON EVK_PROTOCOL_SITE EVK_CSV EVK_DATA_ROOT EVK_DINO EVK_VITL
export EVK_OUT_ROOT EVK_VITL_PREFLIGHT_DIR

case "$ACTION" in
  --dry-run|--execute) ;;
  *) echo "usage: $0 [--dry-run|--execute]" >&2; exit 2 ;;
esac

mkdir -p "$EVK_OUT_ROOT"
if ! mkdir "$LOCK" 2>/dev/null; then
  owner="unknown"
  if [[ -r "$LOCK/pid" ]]; then read -r owner < "$LOCK/pid"; fi
  echo "BLOCKED: campaign lock already exists ($owner): $LOCK" >&2
  exit 2
fi
cleanup_lock() {
  local owner=""
  if [[ -r "$LOCK/pid" ]]; then read -r owner < "$LOCK/pid"; fi
  if [[ "$owner" == "pid=$$" ]]; then
    rm -f "$LOCK/pid"
    rmdir "$LOCK" 2>/dev/null || true
  fi
}
trap cleanup_lock EXIT
echo "pid=$$" > "$LOCK/pid"

if [[ "$ACTION" == "--dry-run" ]]; then
  : > "$EVK_OUT_ROOT/campaign_commands.log"
fi

bash "$SCRIPT_DIR/preflight_20gb_vitl_peft_r1.sh"

PY_PREFIX="$EVK_ROOT/code/baselines:$EVK_ROOT/code"
if [[ -n "$EVK_PROTOCOL_SITE" ]]; then
  PY_PREFIX="$EVK_PROTOCOL_SITE:$PY_PREFIX"
fi
export PYTHONPATH="$PY_PREFIX${PYTHONPATH:+:$PYTHONPATH}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

CSV_SHA256=$(sha256sum "$EVK_CSV" | awk '{print $1}')
DINO_SHA256=$(sha256sum "$EVK_DINO" | awk '{print $1}')
VITL_SHA256=$(sha256sum "$EVK_VITL" | awk '{print $1}')
GIT_COMMIT=$(git -C "$EVK_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)

BASE=(
  --csv_path "$EVK_CSV"
  --data_root "$EVK_DATA_ROOT"
  --data_pipeline ijepa_r1
  --mode ordinal
  --train_bs 8
  --eval_bs 4
  --num_workers 4
  --epochs 30
  --patience 10
  --min_epochs_before_early_stop 25
  --lr 1e-4
  --max_lr 3e-4
  --pct_start 0.2
  --weight_decay 0
  --grad_clip 1
  --focal_gamma 1.2
  --early_stop_metric accuracy
  --loss focal
  --amp
)

VITL_ARCH=(
  --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64
  --image_size 160 --image_patch_size 16 --frames 120 --frame_patch_size 12
  --pool cls --pos_embed_strategy original --patch_embed_strategy center_weighted
  --patch_rgb_reduce sum
)

update_results() {
  "$EVK_PYTHON" "$EVK_ROOT/code/update_20gb_vitl_peft_r1_results.py" \
    || echo "WARNING: result-table refresh failed; run the updater manually." >&2
}

check_vitl_preflight() {
  if [[ "$ACTION" != "--execute" ]]; then return 0; fi
  local manifest="$EVK_VITL_PREFLIGHT_DIR/manifest.json"
  [[ -f "$manifest" ]] || {
    echo "BLOCKED_ADMISSION: missing exact ViT-L PEFT batch-8 preflight: $manifest" >&2
    exit 2
  }
  "$EVK_PYTHON" - "$manifest" "$EVK_VITL" "$VITL_SHA256" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest_path, checkpoint_path, expected_sha = sys.argv[1:]
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
if manifest.get("status") != "PASS":
    raise SystemExit(f"BLOCKED_ADMISSION: ViT-L preflight status={manifest.get('status')}")
if manifest.get("batch_size") != 8 or manifest.get("precision") != "bfloat16":
    raise SystemExit("BLOCKED_ADMISSION: ViT-L preflight protocol is not R1 B8 BF16")
if manifest.get("checkpoint", {}).get("sha256") != expected_sha:
    raise SystemExit("BLOCKED_ADMISSION: ViT-L checkpoint hash differs from preflight")
for row in manifest.get("source", {}).get("files", []):
    path = Path(row["path"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row["sha256"]:
        raise SystemExit(f"BLOCKED_ADMISSION: source changed after preflight: {path}")
expected = {
    "adaptformer", "convpass", "dvpt", "davpt_b2",
    "adaptformer_davpt_b2", "convpass_davpt_b2",
}
if set(manifest.get("variants", {})) != expected:
    raise SystemExit("BLOCKED_ADMISSION: preflight does not contain all six ViT-L variants")
if any(row.get("status") != "PASS" for row in manifest["variants"].values()):
    raise SystemExit("BLOCKED_ADMISSION: at least one ViT-L variant failed admission")
print("ViT-L exact six-variant B8 BF16 admission verified")
PY
}

verify_bundle() {
  local out=$1 name=$2 family=$3 seed=$4
  "$EVK_PYTHON" - "$out" "$name" "$family" "$seed" "$CAMPAIGN" "$CSV_SHA256" "$DINO_SHA256" "$VITL_SHA256" <<'PY'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
name, family, seed, campaign, csv_sha, dino_sha, vitl_sha = sys.argv[2:]
seed = int(seed)
meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
metrics_path = out / "test_evaluation" / "test_metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
manifest = meta.get("run_manifest", {})
assert manifest.get("campaign") == campaign, "campaign mismatch in meta.run_manifest"
assert manifest.get("run_name") == name, "run name mismatch in meta.run_manifest"
assert manifest.get("family") == family, "family mismatch in meta.run_manifest"
assert manifest.get("seed") == seed, "seed mismatch in meta.run_manifest"
assert manifest.get("csv_sha256") == csv_sha, "CSV hash mismatch in run manifest"
expected_checkpoint_sha = dino_sha if family == "native_3dino" else vitl_sha
assert manifest.get("pretrained_sha256") == expected_checkpoint_sha, "pretrained hash mismatch"
cfg = meta.get("config", {})
assert cfg.get("seed") == seed
assert cfg.get("data_pipeline") == "ijepa_r1"
assert cfg.get("train_bs") == 8 and cfg.get("eval_bs") == 4
assert cfg.get("grad_accum_steps", 1) == 1
assert cfg.get("num_workers") == 4 and cfg.get("amp") is True
kwargs = meta.get("model_kwargs", {})
assert kwargs.get("validation_selected_only") is True
if family == "native_3dino":
    assert kwargs.get("adapter_mode") == "v3_legacy_exact"
    expected_mix = "none" if "no_densebus" in name else "mean"
    expected_prompt = "davpt" if "davpt_b2" in name else "none"
    assert kwargs.get("dense_mix") == expected_mix
    assert kwargs.get("prompt_mode") == expected_prompt
    assert bool(kwargs.get("use_prompt_ml")) == (expected_prompt == "davpt")
    if expected_prompt == "davpt":
        assert kwargs.get("num_prompts") == 5 and kwargs.get("guided_prompts") == 5
        assert kwargs.get("ml_beta") == 0.05 and kwargs.get("ml_lambda") == 0.05
        assert kwargs.get("ml_last_n") == 1 and kwargs.get("prompt_head_mode") == "cls"
else:
    assert kwargs.get("adapter_mode") == "identity"
    assert kwargs.get("pre_adapter_mode") == "identity"
    assert kwargs.get("post_adapter_mode") == "identity"
    assert kwargs.get("window") == 0
    assert kwargs.get("pos_embed_strategy") == "original"
    assert kwargs.get("patch_embed_strategy") == "center_weighted"
    expected_prompt = "davpt" if "davpt_b2" in name else ("dvpt" if "dvpt" in name else "none")
    expected_peft = (
        "adaptformer" if "adaptformer" in name else
        "convpass" if "convpass" in name else "none"
    )
    assert kwargs.get("prompt_mode") == expected_prompt
    assert kwargs.get("peft_mode") == expected_peft
    if expected_prompt == "davpt":
        assert kwargs.get("num_prompts") == 5 and kwargs.get("guided_prompts") == 5
        assert kwargs.get("use_prompt_ml") is True
        assert kwargs.get("ml_beta") == 0.05 and kwargs.get("ml_lambda") == 0.05
        assert kwargs.get("ml_layers") == "last1" and kwargs.get("ml_pool") == "mean"
if not isinstance(metrics.get("test_best_acc"), dict):
    raise SystemExit("selected test metrics missing test_best_acc")
required = [
    out / "best_acc.pt",
    out / "training_curves.png",
    out / "test_evaluation" / "predictions.npz",
]
if any(not path.is_file() for path in required):
    raise SystemExit("full artifact bundle is incomplete")
names = {path.name for path in (out / "test_evaluation").iterdir() if path.is_file()}
if not any(name.endswith("_confusion.png") or name == "confusion.png" for name in names):
    raise SystemExit("confusion matrix artifact is missing")
if not any(name.endswith("_per_class.csv") or name == "per_class.csv" for name in names):
    raise SystemExit("per-class metrics/AUC CSV is missing")
print(f"verified complete R1 artifact bundle: {out}")
PY
}

run_one() {
  local family=$1 name=$2 seed=$3 checkpoint=$4 module=$5
  shift 5
  local out="$EVK_OUT_ROOT/$family/$name"
  local done="$out/test_evaluation/test_metrics.json"
  local command=("$EVK_PYTHON" -m "$module" "${BASE[@]}" --out_dir "$out" \
    --pretrained_path "$checkpoint" --seed "$seed" --validation_selected_only "$@")

  if [[ "$ACTION" == "--dry-run" ]]; then
    {
      printf '%q ' env "EVK_RUN_MANIFEST=$out/run_manifest.json" "${command[@]}"
      echo
    } | tee -a "$EVK_OUT_ROOT/campaign_commands.log"
    return 0
  fi

  if [[ -f "$done" ]]; then
    if verify_bundle "$out" "$name" "$family" "$seed"; then
      echo "SKIP VERIFIED COMPLETE: $name"
      update_results
      return 0
    fi
    echo "REVIEW_REQUIRED: metrics exist but the run does not match this queue: $out" | tee "$out/REVIEW_REQUIRED"
    update_results
    return 2
  fi
  if [[ -d "$out" ]] && find "$out" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "REVIEW_REQUIRED: refusing to overwrite partial output: $out" | tee "$out/REVIEW_REQUIRED"
    update_results
    return 2
  fi

  mkdir -p "$out"
  "$EVK_PYTHON" - "$out/run_manifest.json" "$CAMPAIGN" "$name" "$family" "$seed" \
    "$checkpoint" "$CSV_SHA256" "$DINO_SHA256" "$VITL_SHA256" "$GIT_COMMIT" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
campaign, name, family, seed, checkpoint, csv_sha, dino_sha, vitl_sha, commit = sys.argv[2:]
path.write_text(json.dumps({
    "campaign": campaign, "run_name": name, "family": family, "seed": int(seed),
    "pretrained_path": checkpoint,
    "pretrained_sha256": dino_sha if family == "native_3dino" else vitl_sha,
    "csv_sha256": csv_sha, "git_commit": commit,
    "data_pipeline": "ijepa_r1", "train_bs": 8, "grad_accum_steps": 1,
    "eval_bs": 4, "train_workers": 4, "eval_workers": 2,
    "precision": "bfloat16", "concurrency": "one GPU trainer",
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

  {
    printf '%q ' env "EVK_RUN_MANIFEST=$out/run_manifest.json" "${command[@]}"
    echo
  } > "$out/command.txt"
  : > "$out/RUNNING"
  update_results
  echo "RUN $(date -Is) $name"
  cat "$out/command.txt"
  set +e
  env EVK_RUN_MANIFEST="$out/run_manifest.json" "${command[@]}" 2>&1 | tee "$out/queue.stdout.log"
  local status=${PIPESTATUS[0]}
  set -e
  rm -f "$out/RUNNING"
  if (( status != 0 )); then
    if grep -Eiq "out of memory|cuda out|NVML_SUCCESS|CUDACachingAllocator" "$out/queue.stdout.log"; then
      echo "BLOCKED_ADMISSION: trainer failed at fixed batch 8; no automatic retry or batch change" | tee "$out/BLOCKED_ADMISSION"
    else
      echo "FAILED: trainer exited with status $status" | tee "$out/FAILED"
    fi
    update_results
    return "$status"
  fi
  if [[ ! -f "$done" ]]; then
    echo "FAILED: trainer exited without test metrics" | tee "$out/FAILED"
    update_results
    return 1
  fi
  if ! verify_bundle "$out" "$name" "$family" "$seed"; then
    echo "FAILED: completed run is missing required R1 artifacts or metadata" | tee "$out/FAILED"
    update_results
    return 1
  fi
  echo "COMPLETE $(date -Is) $name" | tee "$out/COMPLETE"
  update_results
}

if [[ "$ACTION" == "--execute" ]]; then
  check_vitl_preflight
fi
update_results

DAVPT_B2_NATIVE=(
  --prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml
  --ml_beta 0.05 --ml_lambda 0.05 --ml_margin 0.1 --ml_alpha 32
  --ml_pool mean --ml_last_n 1 --task_grad_to_prompt on --last_prompt_to_head off
  --prompt_head_mode cls
)
DAVPT_B2_VITL=(
  --prompt_mode davpt --num_prompts 5 --guided_prompts 5 --use_prompt_ml
  --ml_beta 0.05 --ml_lambda 0.05 --ml_margin 0.1 --ml_alpha 32
  --ml_pool mean --ml_layers last1 --task_grad_to_prompt on --last_prompt_to_head off
)

# Group 1: retain both v3 adapters; remove only the DenseBus/history inputs.
for seed in 42 43 44 45 46; do
  run_one native_3dino "3dino_no_densebus_r1_seed${seed}" "$seed" "$EVK_DINO" \
    densetransformer_3dino.train --adapter_mode v3_legacy_exact --dense_mix none \
    --window 0 --prompt_mode none
done

# Group 2a: fixed arithmetic mean of all prior pre/post buses, no DA-VPT.
for seed in 42 43 44 45 46; do
  run_one native_3dino "3dino_densebus_mean_r1_seed${seed}" "$seed" "$EVK_DINO" \
    densetransformer_3dino.train --adapter_mode v3_legacy_exact --dense_mix mean \
    --window 0 --prompt_mode none
done

# Group 2b: same DenseBus mean with DA-VPT B2.
for seed in 42 43 44 45 46; do
  run_one native_3dino "3dino_densebus_mean_davpt_b2_r1_seed${seed}" "$seed" "$EVK_DINO" \
    densetransformer_3dino.train --adapter_mode v3_legacy_exact --dense_mix mean \
    --window 0 "${DAVPT_B2_NATIVE[@]}"
done

check_vitl_preflight

VITL_NO_PEFT=(
  --adapter_mode identity --pre_adapter_mode identity --post_adapter_mode identity
  --window 0 --dense_mix concat
)
VITL_NO_PROMPT=(--prompt_mode none)

# Group 3: ViT-L/16 only, no EViKO v3 adapters or DenseBus. Queue order follows
# the user list; AdaptFormer/ConvPass hybrids train the PEFT branch with B2.
run_one vitl "vitl_adaptformer_r1_seed42" 42 "$EVK_VITL" densetransformer.train \
  "${VITL_ARCH[@]}" "${VITL_NO_PEFT[@]}" "${VITL_NO_PROMPT[@]}" \
  --peft_mode adaptformer --adaptformer_down_dim 64
run_one vitl "vitl_convpass_r1_seed42" 42 "$EVK_VITL" densetransformer.train \
  "${VITL_ARCH[@]}" "${VITL_NO_PEFT[@]}" "${VITL_NO_PROMPT[@]}" \
  --peft_mode convpass --convpass_dim 16
run_one vitl "vitl_dvpt_vanilla_r1_seed42" 42 "$EVK_VITL" densetransformer.train \
  "${VITL_ARCH[@]}" "${VITL_NO_PEFT[@]}" --prompt_mode dvpt \
  --dvpt_num_prompts 50 --dvpt_latent_dim 20
run_one vitl "vitl_davpt_b2_r1_seed42" 42 "$EVK_VITL" densetransformer.train \
  "${VITL_ARCH[@]}" "${VITL_NO_PEFT[@]}" "${DAVPT_B2_VITL[@]}"
run_one vitl "vitl_adaptformer_davpt_b2_r1_seed42" 42 "$EVK_VITL" densetransformer.train \
  "${VITL_ARCH[@]}" "${VITL_NO_PEFT[@]}" "${DAVPT_B2_VITL[@]}" \
  --peft_mode adaptformer --adaptformer_down_dim 64
run_one vitl "vitl_convpass_davpt_b2_r1_seed42" 42 "$EVK_VITL" densetransformer.train \
  "${VITL_ARCH[@]}" "${VITL_NO_PEFT[@]}" "${DAVPT_B2_VITL[@]}" \
  --peft_mode convpass --convpass_dim 16

echo "PASS_QUEUE_$CAMPAIGN"

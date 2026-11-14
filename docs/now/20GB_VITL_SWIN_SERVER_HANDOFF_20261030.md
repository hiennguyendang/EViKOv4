# 20GB ViT-L/Swin Campaign — Server Handoff

Date: 2026-10-30

Execution scope was revised on 2026-11-02. The Swin runs are canceled because
their checkpoint preflight was incomplete. Keep the currently admitted
non-Swin ViT-L runs, then run native 3DINO DA-VPT A1 seeds 43–46 for both
DenseBus concat and weighted-sum, alongside completed seed 42. See the
execution update in `20GB_VITL_SWIN_CAMPAIGN_20261030.md` and the continuation
launcher `code/run_20gb_davpt_a1_multiseed.sh`.

This is the operational handoff for the 19-run R1 campaign in
`docs/now/20GB_VITL_SWIN_CAMPAIGN_20261030.md`. It is written for a coding
agent or operator on the remote server. The local workstation has not been
used to validate server paths, CUDA, checkpoints or data.

## 1. Read before running

Read in this order:

1. `docs/now/README.md`
2. `code/PROTOCOL.md`
3. `docs/now/20GB_MIGRATION_CURRENT_STATUS_20260921.md`
4. `docs/now/20GB_PROTOCOL_MIGRATION_DECISION_20260917.md`
5. `docs/now/HUNGPH_LIVE_RESULTS_20GB.md`
6. `docs/now/3DINO_DENSETRANSFORMER_DAVPT_TECHNICAL_SPEC_20261012.md`
7. `docs/now/DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`
8. `docs/now/20GB_VITL_SWIN_CAMPAIGN_20261030.md`
9. `code/baselines/densetransformer_3dino/src/model.py`
10. `code/baselines/densetransformer/src/model.py`
11. `code/baselines/denseswin2/src/model.py`
12. `code/baselines/denseswin2/src/stage_model.py`
13. `code/preflight_20gb_vitl_swin_campaign.sh`
14. `code/run_20gb_vitl_swin_campaign.sh`

The run command and artifacts override a design document if they disagree. Do
not infer that a stale queue is active from a document alone.

## 2. Resolve server paths first

Before launching anything, inspect the remote filesystem and set these variables
to the actual paths. Do not edit source files to bake in machine-specific
paths.

```bash
export EVK_ROOT=/path/to/EViKO
export EVK_PYTHON=/path/to/mri_venv/bin/python
export EVK_PROTOCOL_SITE=/path/to/evk_runtime/protocol_site
export EVK_CSV=/path/to/unified_xray_mri_label.csv
export EVK_DATA_ROOT=/path/to/MRI_Numpy
export EVK_DINO=/path/to/3dino_vit_weights.pth
export EVK_VITL=/path/to/actual_vit_large_patch16_224_in21k_checkpoint.pth
export EVK_SWIN=/path/to/supervised_suprem_swinunetr_2100.pth
export EVK_OUT_ROOT=$EVK_ROOT/output/20gb_vitl_swin_20261030
```

The ViT-L path is intentionally not hard-coded because the current local
workspace does not certify its server filename. It must be a ViT-L/16
ImageNet-21k state dict, not ViT-B/16 or ViT-L/32. The loader will reject shape
or key-layout mismatches. The Swin path must be the supplied SuPreM encoder
checkpoint; its decoder is discarded.

Record the following before running:

- CSV SHA256, expected to be
  `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`;
- MRI root, one sample NPZ key/shape/dtype;
- SHA256 and byte size of all three pretrained files;
- `git rev-parse HEAD`, `git status --short`, and source tree hash;
- Python, PyTorch, CUDA, GPU/MIG slice and cgroup CPU quota;
- whether `EVK_PROTOCOL_SITE` is needed in `PYTHONPATH`.

If any data path, model path, checkpoint identity or hash is unclear, stop and
ask before launching. A path that merely exists is not proof that it contains
the validated content.

## 3. Static preflight

From the repository root:

```bash
cd "$EVK_ROOT"
bash code/preflight_20gb_vitl_swin_campaign.sh
```

The preflight writes
`$EVK_OUT_ROOT/preflight_report.txt`. It checks:

- all required files and directories;
- the validated CSV hash;
- checkpoint hashes and sizes;
- CUDA visibility and available memory;
- Python dependencies;
- cgroup CPU quota and visible CPU count;
- the fixed batch/worker request.

It does not lower batch, alter workers, start a trainer or prove that every
model fits. A successful static preflight is not a model memory admission.

For the ImageNet ViT-L loader and SDPA path, run the existing model preflight
separately before allowing the ViT-L group to start:

```bash
PYTHONPATH="$EVK_ROOT/code/baselines:$EVK_ROOT/code" \\
  "$EVK_PYTHON" code/baselines/densetransformer/preflight_vitl.py \\
  --pretrained_path "$EVK_VITL" \\
  --csv_path "$EVK_CSV" \\
  --batch 8 \\
  --out_dir "$EVK_OUT_ROOT/vitl_preflight"
```

This check must either report a successful BF16 batch-8 dry-run or leave a
durable blocked manifest. Do not replace it with batch 4. The stage-level Swin
model has no equivalent local shortcut yet; its first real Swin run is the
admission test and is handled by the queue's failure marker.

## 4. Queue behavior

The queue is serial: one GPU trainer at a time. It creates
`$EVK_OUT_ROOT/.campaign.lock` and refuses a second master. It skips only a
run with a completed
`test_evaluation/test_metrics.json`. It does not automatically resume a
partial run, because an OOM or an interrupted epoch needs a human checkpoint
audit first.

When `--execute` reaches Group 3, it requires
`$EVK_OUT_ROOT/vitl_preflight/manifest.json` to contain `"status": "PASS"`.
Run the ViT-L preflight in Section 3 before starting the queue; the queue will
not silently bypass a blocked batch-8 admission.

Dry-run command generation:

```bash
bash code/run_20gb_vitl_swin_campaign.sh --dry-run
```

The dry-run still performs static preflight and records commands in
`campaign_commands.log`, but does not train.

Detached execution:

```bash
nohup bash code/run_20gb_vitl_swin_campaign.sh --execute \
  > "$EVK_OUT_ROOT/campaign.master.stdout.log" 2>&1 < /dev/null &
echo $!
```

The remote process must be detached from the local IDE/SSH session. After
launch, open a new server shell and verify:

```bash
ps -fp <MASTER_PID>
cat "$EVK_OUT_ROOT/.campaign.lock/pid"
tail -n 50 "$EVK_OUT_ROOT/campaign.master.stdout.log"
find "$EVK_OUT_ROOT" -name test_metrics.json -printf '%TY-%Tm-%Td %TH:%TM %p\\n'
```

Do not launch a second master if the first one is alive. The queue must not be
run in parallel with another GPU trainer on this 20GB slice.

## 5. Exact protocol checks

Every run directory must show:

```text
data_pipeline=ijepa_r1
train_bs=8
eval_bs=4
num_workers=4
amp=true
epochs=30
patience=10
min_epochs_before_early_stop=25
loss=focal
focal_gamma=1.2
early_stop_metric=accuracy
```

The queue uses no gradient accumulation. Do not add it to make a run fit while
calling the result equivalent to the requested physical batch.

The test result must come from the validation-selected checkpoint. Do not
choose between checkpoints using test Accuracy for a final claim. Preserve
legacy exploratory tables separately if a watcher produces them.
## 6. Group-specific checks

### Native 3DINO

Group 1 must report:

- native 3DINO ViT-L/24;
- v3-legacy pre/channel and post/spatial adapters still present;
- `dense_mix=none`;
- DA-VPT B2 with five prompts and ML on.

Group 2 must report:

- `dense_mix=concat` or `weighted_sum`;
- five raw prompts;
- A1 ML off;
- CLS-only head.

Do not interpret `dense_mix=none` as native full-history W24. The code uses an
explicit internal adapter window of zero for that ablation.

### ImageNet ViT-L

The loader audit must show the expected 24-block, 1024-dimensional source
contract and center-weighted patch inflation. The generic attention path uses
SDPA so that it does not materialize the quadratic attention tensor.

The six run names distinguish the two DenseBus rules and the three prompt
states: none, DA-VPT B2 and vanilla DVPT. The DVPT control uses 50 prompts and
latent dimension 20. It is not allowed to receive DA-VPT ML guidance.

### Stage-level Swin

The stage entrypoint is `python -m denseswin2.stage_train`, not the old
per-block `denseswin2.train`. Confirm in `meta.json` that the model reports
`stage_level=true`. The decoder is never loaded or trained.

Stage order is:

```text
patch embedding
  -> pre adapter + pre DenseBus history
  -> frozen Swin stage 1
  -> post adapter + post DenseBus history
  -> stage prompt residual if enabled
  -> repeat for stages 2, 3, 4
  -> mean pool final stage -> five-way head
```

This is the agreed project-level stage analogue. It must not be described as
exact token-level DA-VPT inside every Swin attention window.

## 7. Failure handling

### Memory failure

If a trainer log contains CUDA OOM, NVML allocator assertion or
`CUDACachingAllocator` failure, the queue writes
`BLOCKED_ADMISSION` in that run directory and stops. Preserve:

- complete stdout/stderr;
- command line;
- preflight report;
- GPU and CPU information;
- any checkpoint produced before failure;
- peak memory values if available.

Do not reduce batch automatically. Decide separately whether to redesign the
run for a later campaign.

### Non-memory failure

The queue writes `FAILED`. Inspect source, import paths, checkpoint identity,
data sample loading and the exact traceback. Do not label it as an OOM merely
because the process stopped.

### Interruption/resume

After a disconnect or server restart, first verify process identity and latest
checkpoint. Resume only from a validated `last.pt` with an explicit command
and record the resume event in the run provenance. Never overwrite the only
partial log. The queue intentionally does not guess whether a partial epoch is
safe to resume.

## 8. Completion audit

For each completed run, check:

```text
meta.json
command.txt or campaign_commands.log
training_log.txt
training_curves.png
best_acc.pt
last.pt
test_evaluation/test_metrics.json
test_evaluation/*confusion*
test_evaluation/*per_class*
test_evaluation/predictions.npz
trainable_only.pth (PEFT runs)
pretrained-load audit
peak VRAM
source/data/checkpoint hashes
```

Then update the appropriate live results document only after verifying that the
row's metrics all came from the same validation-selected checkpoint. Report
memory-blocked and failed runs explicitly; do not silently omit them.

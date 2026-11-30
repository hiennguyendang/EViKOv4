# Server Agent Handoff — 20GB ViT-L PEFT R1 Campaign

Date: 2026-11-13  
Companion run manifest: `docs/now/20GB_VITL_PEFT_R1_CAMPAIGN_20261113.md`  
Automated queue: **21 runs**, serial: 15 native 3DINO then 6 ImageNet ViT-L/16.
Planned extension: five standalone native 3DINO + PAdapter runs after that
queue (26 runs total, still serial).

This document is for the coding agent/operator on the 20GB server. The local
workspace prepared the code and instructions and passed a validation-only
PAdapter batch-2 smoke. Server data/CSV/checkpoint paths, GPU state, and batch-8
model admission still need verification there.

## 1. Read before touching the queue

This checkout currently has no `docs/now/README.md`; begin with this handoff
and the companion campaign manifest. Treat `docs/now/PROJECT_STATE.md` as
historical orientation because its snapshot may be stale.

Read in this order:

1. `code/PROTOCOL.md` — read the source-of-truth and metric/checkpoint rules; its historical worker counts do not override current 20GB settings.
2. `docs/now/20GB_PROTOCOL_MIGRATION_DECISION_20260917.md`
3. `docs/now/20GB_MIGRATION_CURRENT_STATUS_20260921.md` — R1 input pipeline, server Python, worker and resource history.
4. `docs/now/HUNGPH_LIVE_RESULTS_20GB.md` — identify completed runs; the earlier no-DenseBus + DA-VPT B2 seeds are a different configuration.
5. `docs/now/3DINO_DENSETRANSFORMER_DAVPT_TECHNICAL_SPEC_20261012.md`
6. `docs/now/DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`
7. `docs/now/20GB_VITL_PEFT_R1_CAMPAIGN_20261113.md`
8. `code/baselines/densetransformer_3dino/train.py`
9. `code/baselines/densetransformer_3dino/src/model.py`
10. `code/baselines/densetransformer_3dino/src/native_peft.py`
11. `code/baselines/densetransformer/train.py`
12. `code/baselines/densetransformer/src/model.py` — including `load_pretrain`, the new `peft_mode` branches, and `UnifiedDenseTransformer.forward`.
13. `code/baselines/common/config.py`, `data.py`, `engine.py`, `runner.py`, and `viz.py`.
14. `code/baselines/ijepa/data.py` — exact R1 data transform.
15. `code/baselines/densetransformer/preflight_vitl_peft_r1.py`
16. `code/preflight_20gb_vitl_peft_r1.sh`
17. `code/run_20gb_vitl_peft_r1_20261113.sh`
18. `code/update_20gb_vitl_peft_r1_results.py`
19. `code/update_migration_live_results.py` — its shared lock and preservation of independently managed result sections.
20. `code/baselines/padapter/README.md`, `UPSTREAM.md`, `train.py`, `src/model.py`, and `preflight_r1.py` — the standalone PAdapter extension.

The actual executed `command.txt`, `run_manifest.json`, `meta.json`, stdout,
checkpoints and artifacts are final evidence for a completed run. If they
disagree with a design document, stop and record the discrepancy before
changing source or continuing.

## 2. Resolve paths and verify server identity

Do not assume the local machine's drive paths or an old server mount. Resolve
each path on the server and set the environment explicitly:

```bash
cd /path/to/EViKO
export EVK_ROOT="$PWD"
export EVK_PYTHON=/verified/path/to/project-venv/bin/python
export EVK_PROTOCOL_SITE=
export EVK_CSV=/verified/path/to/unified_xray_mri_label.csv
export EVK_DATA_ROOT=/verified/path/to/SAG_3D_DESS_v2_full/MRI_Numpy
export EVK_DINO=/verified/path/to/3dino_vit_weights.pth
export EVK_VITL=/verified/path/to/vit_large_patch16_224_in21k_checkpoint.pth
export EVK_OUT_ROOT="$EVK_ROOT/output/20gb_vitl_peft_r1_20261113"
export EVK_VITL_PREFLIGHT_DIR="$EVK_OUT_ROOT/vitl_preflight"
```

`EVK_PROTOCOL_SITE` is optional; set it to the server's approved protocol
overlay if this Python environment requires it. Do not substitute a random
Python executable just because it imports PyTorch.

Before starting, record/check:

- `git rev-parse HEAD`, `git status --short`, and the source hashes emitted by the static preflight;
- the actual cgroup CPU quota (`cat /sys/fs/cgroup/cpu.max`) and `nproc`; `nproc` alone may report host CPUs rather than the quota;
- `nvidia-smi`, visible MIG/GPU identity, free VRAM, BF16 support, and that no other GPU trainer is active;
- free space on the output filesystem;
- CSV SHA256. It must match the validated R1 CSV hash `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`;
- at least one referenced NPZ from each split, key `data`, shape `(120,160,160)`, dtype `uint16`;
- SHA256 and byte size of both checkpoints.

The static preflight repeats the CSV/split/sample and CUDA checks and writes
`$EVK_OUT_ROOT/static_preflight.txt`. It stops if the CSV hash or sample
contract differs. For the 3DINO checkpoint, compare its identity/hash with the
current 20GB handoff and inspect the strict model load audit. For ViT-L, confirm
the file is actually ImageNet-21k ViT-L/16 with a supported bare timm or bare
Hugging Face ViT state-dict layout. The loader must report all required
backbone keys loaded and no unexpected keys. `missing_keys` may list newly
initialized PEFT modules, prompts and the KL head; check that no required
pretrained backbone tensor is missing. A filename or file existence alone
does not prove identity. If a path, hash, data split or model
identity is uncertain, ask before launching.

If the measured CPU quota is not the expected four CPUs, or GPU identity/free
memory differs materially from the current 20GB server, report it before the
campaign. Keep train/eval workers at 4/2 unless the user approves a protocol
change.

## 3. Static preflight and exact ViT-L admission

Run the static checks from the repository root:

```bash
bash code/preflight_20gb_vitl_peft_r1.sh
```

This confirms the CSV hash and sampled MRI file contract, prints the two
checkpoint hashes, Python/PyTorch/CUDA/GPU details, CPU quota and source hashes.
It does not train a model.

Then run the ViT-L-specific B8 BF16 preflight **before starting the queue**.
It runs forward/backward admission passes for all six exact ViT-L variants,
including DA-VPT metric loss where used, and writes a manifest. It is an
operational admission check with synthetic input, not a research run and not a
test-set evaluation.

```bash
PYTHONPATH="${EVK_PROTOCOL_SITE:+$EVK_PROTOCOL_SITE:}$EVK_ROOT/code/baselines:$EVK_ROOT/code" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  "$EVK_PYTHON" "$EVK_ROOT/code/baselines/densetransformer/preflight_vitl_peft_r1.py" \
  --pretrained_path "$EVK_VITL" \
  --batch 8 \
  --out_dir "$EVK_VITL_PREFLIGHT_DIR"
```

The manifest must say `status: PASS`, contain all six variant names, show a
complete pretrained load audit and finite gradients, and match the ViT-L
checkpoint SHA256 that the queue sees. The queue verifies the manifest and
source hashes before execution. If a variant OOMs or fails to load, stop and
ask; do not lower batch 8, omit a run, or manually mark the preflight PASS.

## 4. Queue order and execution

First print and review every command:

```bash
bash code/run_20gb_vitl_peft_r1_20261113.sh --dry-run
```

The dry run first runs the static environment/data/checkpoint preflight, then
writes command lines to `$EVK_OUT_ROOT/campaign_commands.log`; it does not
launch training. Each dry run starts a fresh command log so stale commands do
not get mixed with the current manifest. The queue then runs:

1. 3DINO no DenseBus, no DA-VPT, seeds 42–46;
2. 3DINO DenseBus mean, no DA-VPT, seeds 42–46;
3. 3DINO DenseBus mean + DA-VPT B2, seeds 42–46;
4. ViT-L Adaptformer, seed 42;
5. ViT-L Convpass, seed 42;
6. ViT-L vanilla DVPT, seed 42;
7. ViT-L DA-VPT B2, seed 42;
8. ViT-L Adaptformer + DA-VPT B2, seed 42;
9. ViT-L Convpass + DA-VPT B2, seed 42.

Within each five-seed group, run seeds 42, 43, 44, 45, 46 sequentially. Group
1 retains both v3 adapters but passes `dense_mix=none`; Groups 2a/2b use fixed
arithmetic mean of prior buses with full-history W24. Group 2b and all named
ViT-L DA-VPT rows use five prompts, B2 `beta=lambda=.05`, last-layer ML, and a
CLS-only head. The native 3DINO CLI sets this with `ml_last_n=1`; the generic
ViT-L CLI uses `ml_layers=last1`. ViT-L rows have no EViKO v3 adapters or
DenseBus.

The existing launcher contains only these 21 runs. After it completes and its
GPU process has exited, run the five PAdapter seeds below, one after another.
Do not run them concurrently with the queue or each other.

### Standalone extension — 3DINO + PAdapter, seeds 42–46

The local validation-only batch-2 smoke passed on an RTX 4060 Laptop GPU:
input `[2,1,120,160,160]`, logits `[2,5]`, finite normalized probabilities,
342 checkpoint keys loaded, and no missing/unexpected keys. It loaded only
validation MRI volumes; it did not train or evaluate metrics. Its checkpoint hash was
`b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`. Verify
the server's resolved paths and checkpoint hash before relying on this result;
the local smoke does not prove batch-8 admission on the 20GB server.

PAdapter uses the upstream image defaults from pinned revision
`e0084f4a9d86fca11e41bfc76bd1c64f5991bddd`: `x_p`, `add`, `p_a_m`, bottleneck
32, scalar setting `0.` (learnable, initialized to one). It applies one
position-specific adapter before MHSA in each native 3DINO block, over 1001
tokens at width 1024. The frozen 3DINO backbone has no EViKO CNN adapters,
DenseBus, or DA-VPT in these runs. Trainable parameters: 3,158,557 including the
five-class head.

First run the synthetic R1 batch-8 BF16 admission check. It reads no MRI data
and writes no training checkpoint:

```bash
PYTHONPATH="${EVK_PROTOCOL_SITE:+$EVK_PROTOCOL_SITE:}$EVK_ROOT/code/baselines:$EVK_ROOT/code" \
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  "$EVK_PYTHON" "$EVK_ROOT/code/baselines/padapter/preflight_r1.py" \
  --pretrained_path "$EVK_DINO" --batch 8
```

Proceed only if it reports `status: PASS`, finite gradients for every trainable
parameter, and the expected checkpoint load audit. If it fails, preserve the
output and stop; keep the shared batch size at 8 pending a decision.

Then run the five-seed experiment serially. Each seed gets its own output
directory; the shell loop stops on the first failed run:

```bash
export PYTHONPATH="${EVK_PROTOCOL_SITE:+$EVK_PROTOCOL_SITE:}$EVK_ROOT/code/baselines:$EVK_ROOT/code"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
set -e
for seed in 42 43 44 45 46; do
  out="$EVK_OUT_ROOT/native_3dino/3dino_padapter_r1_seed${seed}"
  if [[ -e "$out" ]]; then
    echo "STOP: inspect existing PAdapter output before retrying: $out" >&2
    exit 2
  fi
  "$EVK_PYTHON" "$EVK_ROOT/code/baselines/padapter/train.py" \
    --csv_path "$EVK_CSV" --data_root "$EVK_DATA_ROOT" \
    --pretrained_path "$EVK_DINO" \
    --out_dir "$out" \
    --data_pipeline ijepa_r1 --mode ordinal --seed "$seed" \
    --train_bs 8 --eval_bs 4 --num_workers 4 --grad_accum_steps 1 \
    --epochs 30 --patience 10 --min_epochs_before_early_stop 25 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --weight_decay 0 \
    --focal_gamma 1.2 --grad_clip 1 --early_stop_metric accuracy \
    --loss focal --padapter_bottleneck 32 --padapter_dropout 0 --amp
done
```

The PAdapter trainer sets validation-only checkpoint selection internally;
`best_acc.pt` is selected by validation Accuracy and test is evaluated once.
Do not append `--validation_selected_only`: that option is not defined by this
trainer. These five runs write to the output paths above but are outside the 21-run
launcher and its automated result-table updater. Preserve the full artifact
bundle for all five seeds and enter the results in the live table separately
after review.

Only one GPU trainer runs at a time. The queue takes a campaign lock and starts
the next run only after the current trainer exits and its bundle is checked.
The output root also contains a per-run PID-independent manifest, command,
stdout and status markers. The master should survive SSH/IDE disconnection:

```bash
nohup bash code/run_20gb_vitl_peft_r1_20261113.sh --execute \
  > "$EVK_OUT_ROOT/campaign.master.stdout.log" 2>&1 < /dev/null &
echo $!
```

From a new server shell, check the master and current trainer:

```bash
cat "$EVK_OUT_ROOT/.campaign.lock/pid"
ps -fp <MASTER_PID>
nvidia-smi
tail -n 80 "$EVK_OUT_ROOT/campaign.master.stdout.log"
```

The queue refreshes only its marked section in
`docs/now/HUNGPH_LIVE_RESULTS_20GB.md` at run start/end and after a failure.
Refresh manually if needed:

```bash
EVK_ROOT="$EVK_ROOT" EVK_OUT_ROOT="$EVK_OUT_ROOT" \
  "$EVK_PYTHON" code/update_20gb_vitl_peft_r1_results.py
```

The results updater uses the canonical live-results file lock, so it will not
rewrite the older campaign sections.

## 5. Protocol and result audit per run

Each completed `meta.json` must record `data_pipeline=ijepa_r1`, seed, physical
train batch 8, evaluation batch 4, `grad_accum_steps=1`, train workers 4,
BF16 AMP, 30-epoch scheduler horizon, focal loss, and validation-selected-only
testing. Evaluation workers are half the configured train workers (2).

For 3DINO, confirm:

- native ViT-L/24 checkpoint load audit is complete;
- `adapter_mode=v3_legacy_exact` and pre/channel + post/spatial adapters remain enabled;
- Group 1 has `dense_mix=none`, `prompt_mode=none`;
- Groups 2a/2b have `dense_mix=mean` and full history;
- only Group 2b has `prompt_mode=davpt`, B2 values, and ML enabled.

For ViT-L, confirm:

- ImageNet-21k ViT-L/16 checkpoint and all required source tensors loaded;
- center-weighted patch inflation, RGB sum and original 3D-interpolated position embedding;
- identity EViKO adapters and `window=0` for no DenseBus;
- Adaptformer down dimension 64; Convpass bottleneck 16; DVPT 50 prompts and latent 20;
- only standalone ViT-L DA-VPT and the two named ViT-L hybrids enable B2 ML guidance; the 3DINO B2 arm is Group 2b.

For PAdapter, confirm:

- the resolved `EVK_DINO` path and SHA256 match the checkpoint verified for this run;
- `data_pipeline=ijepa_r1`, seeds 42–46, physical batch 8, eval batch 4, workers 4/2, BF16, and one GPU process at a time;
- the pretrained 3DINO backbone is frozen, while all PAdapter modules and the five-class head are trainable;
- upstream defaults are `x_p` + `add` at `p_a_m`, bottleneck 32 and dropout 0; no EViKO CNN adapter, DenseBus, or DA-VPT is active;
- `best_acc.pt` is chosen using validation Accuracy and the test bundle is generated from that checkpoint only.

The test result must be from validation-selected `best_acc.pt`. Do not compare
`best_acc.pt` and `best_kappa.pt` using test metrics to choose the reported
checkpoint. The bundle must include test metrics, predictions/probabilities,
confusion matrix, per-class CSV/AUC and training curves. A table row without a
full bundle is not a completed run.

## 6. Failure and resume policy

- `BLOCKED_ADMISSION`: likely OOM or a batch-8 memory failure. The queue stops. Keep batch 8 and ask before changing resources or protocol.
- `FAILED`: command/source/runtime error. Preserve stdout, command and partial artifacts; inspect before retrying.
- `REVIEW_REQUIRED`: output exists but does not match the declared run identity or is incomplete. Do not overwrite it.
- No automatic retry, resume, cleanup or concurrent training is performed. Resume only after auditing checkpoint, optimizer/scheduler state, RNG behavior and incomplete-epoch logs, then record the approved continuation command.
- Never delete an output folder to make the queue continue. Choose a new campaign root if the user approves a replacement run.

The full result table and five-seed means are maintained by
`code/update_20gb_vitl_peft_r1_results.py`. Confusion matrices, per-class CSVs,
predictions and curves remain individual run artifacts and must be retained.

# 80GB server run order and PEFT queue - updated 2026-10-10

## Scope

This queue covers the next borrowed 80 GB GPU server. It adds two scientific
views that are not available from the 20 GB migration:

1. full fine-tuning of native 3DINO ViT-L/24;
2. full fine-tuning of ImageNet-21k ViT-L/16 inflated to 3D.

It also runs all seven standard PEFT methods on native 3DINO ViT-L/24. The
2026-10-10 user instruction supersedes the earlier method/backbone assignment
below: no Convpass or SSF exception. The canonical protocol is in
`80GB_SERVER_PROTOCOL_20261008.md`.

The 20 GB results remain the historical anchor. Do not overwrite their output
directories, silently merge their metrics, or treat a native 3DINO PEFT row as
the same method/backbone as an ImageNet ViT-B PEFT row.

All runs in this queue use the `ijepa_r1` data pipeline. The R1 name here
refers to the input normalization/augmentation contract; it does not mean that
the ImageNet ViT-L or native 3DINO backbone was pretrained with I-JEPA.

The following project-specific work remains outside this standard-PEFT queue:

- DA-VPT and ViaPT/C3 hybrid: skip on the 80 GB server and continue only on the
  20 GB server if another run is later requested;
- the outstanding MobileNet run: close it under the 20 GB/R1 lineage or create
  a separately labelled carryover, but do not silently move it into this queue.

## Current PEFT inventory

The repository currently contains the following PEFT families:

| Method | Paper role | Current code path | Current status relevant to this queue |
|---|---|---|---|
| Raw VPT / VPT-Deep | learned shallow/deep visual prompts | `code/baselines/vpt/` | ViT-B baseline pending; seed 42 pilot first |
| Convpass | convolutional bypass adapters | `code/baselines/convpass/` and native 3DINO runner | assigned to the 20 GB queue; not repeated here |
| ViT-LoRA | low-rank attention adaptation | `code/baselines/lora/` | ViT-B baseline pending; native 3DINO port is not the same existing entrypoint |
| Adaptformer | bottleneck adapter in transformer blocks | `code/baselines/adaptformer/` | baseline code exists; no accepted result in the 20 GB table |
| DVPT | prompt-to-image-token/context visual prompting | `code/baselines/dvpt/` | baseline code exists; no accepted result in the 20 GB table |
| SSF | scale-and-shift feature adaptation | `code/baselines/ssf/` and native 3DINO runner | assigned to the 20 GB queue; not repeated here |
| EVP (FFT) | input/frequency visual prompt adaptation | `code/baselines/evp/` | mandatory five-seed queue with `input_type=fft` |
| DA-VPT-inspired | project metric-guided raw VPT | native 3DINO runner, `prompt_mode=davpt` | assigned to the 20 GB queue; not repeated here |
| ViaPT/C3 hybrid | project ViaPT-style PCA/context variant | `code/baselines/densetransformer_3dino/` | assigned to the 20 GB queue; not repeated here |
| EViKO DenseTransformer adapters | project pre/post DenseBus adapters | `code/baselines/densetransformer_3dino/` and `code/eviko_conv/` | project family; report separately from generic PEFT baselines |

The seven standard methods in the current 80 GB queue are raw VPT, ViT-LoRA,
Adaptformer, DVPT, EVP(FFT), SSF, and Convpass. All use the native 3DINO
checkpoint, `ijepa_r1`, and seeds 42–46. This is a new run lineage and does not
reuse seed-42 metrics from the separate 20 GB server.

The existing native 3DINO SSF/Convpass implementations are distinct from the
older ViT-B implementations. Their names must include the backbone, for
example `native_3dino_ssf` versus `vitb_imagenet_ssf`.

## Queue and priority

### P0 - server intake and carryover (intake resolved)

1. The current paths are `/network-volume/hungph/data/unified_xray_mri_label.csv`,
   `/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy`, and this
   workspace's `pretrained/` directory. Per-run manifests record hashes.
2. The native 3DINO and ImageNet ViT-L B8/BF16 full-FT admissions passed; see
   the seed-42 `admission_status.json` artifacts under `output/server_80gb_20261008/full_ft/`.
3. Finish or explicitly close the outstanding MobileNet MoCo/downstream run
   under the 20 GB/R1 lineage before claiming that the migration queue is
   complete.

### P1 - full fine-tuning insight runs (completed)

Run these serially because they train the large backbone and are the most
important capacity/adaptation controls.

| Order | Run family | Seeds | Rule |
|---:|---|---|---|
| 1 | Native 3DINO ViT-L/24 full fine-tuning | 42, then 43/44/45/46 | seed 42 is the admission/final pilot; continue to five seeds only with the same accepted full-FT implementation |
| 2 | ImageNet-21k ViT-L/16 inflated to 3D full fine-tuning | 42, then 43/44/45/46 | keep separate from native 3DINO; no random fallback and no ViT-B-shaped loader |

Both families have seed 42–46 artifacts under `output/server_80gb_20261008/full_ft/`.
The current live-results table is the status source; the next queue stage is
the seven-method native 3DINO PEFT matrix below.

Required output names should encode backbone, training mode, protocol, and
seed, for example:

```text
output/server_80gb_20261008/full_ft/3dino_vitl_native_r1_seed42/
output/server_80gb_20261008/full_ft/vitl_imagenet21k_r1_seed42/
```

The current workspace exposes these entrypoints:

- ImageNet ViT-L/16: `python code/baselines/densetransformer/train.py --full_finetune --dim 1024 --depth 24 --heads 16 --mlp_dim 4096 --dim_head 64 ...`
- Native 3DINO ViT-L/24: `python code/baselines/densetransformer_3dino/train.py --full_finetune ...`

Use the protocol's exact data/pretrained paths, R1 pipeline, B8/eval-B4,
BF16, NW8/NW4, 30 epochs, seed, and validation-Accuracy selection. Seed 42
uses `--admission_then_continue --stop_after_epoch 1`: it verifies the first
epoch and checkpoint resume before continuing the same run. Keep the worker
profile fixed across the five seeds within each backbone group. The 80GB
results updater writes these two groups into the marked section of
`docs/now/HUNGPH_LIVE_RESULTS_20GB.md`, keeping the separate 20GB comparison
tables intact.

### P2 - native 3DINO PEFT, five seeds per method

Run the complete matrix below. Method code lives in
`code/baselines/densetransformer_3dino/src/native_peft.py`, invoked through
`code/baselines/densetransformer_3dino/train.py`.

| Method | Native implementation | Seeds | Run prefix |
|---|---|---|---|
| Raw VPT-Deep | prompts at all 24 blocks; 8 prompts, prompt dim 64 | 42–46 | `3dino_vpt_r1` |
| LoRA | rank 4, alpha 4 on Q/V in all blocks | 42–46 | `3dino_lora_r1` |
| Adaptformer | bottleneck 64 at all blocks | 42–46 | `3dino_adaptformer_r1` |
| DVPT | 50 prompts, latent dim 20, per-block shared MLP | 42–46 | `3dino_dvpt_r1` |
| EVP (FFT) | scale factor 4, frequency parameter 0.25 | 42–46 | `3dino_evp_fft_r1` |
| Convpass | conv bottleneck 16, pre/post bypasses | 42–46 | `3dino_convpass_r1` |
| SSF | scale/shift across patch, block and final features | 42–46 | `3dino_ssf_r1` |

Use `/network-volume/hungph/data/unified_xray_mri_label.csv`, MRI root
`/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy`, pretrained
`pretrained/3dino_vit_weights.pth`, and output root
`output/server_80gb_20261008/native_3dino_peft/`. Keep these rows separate
from previous 20 GB seed-42 runs because their manifests, source/pretrained
hashes and worker profile define a new lineage.

Before full runs, the queue performs one-epoch BF16/R1 admission for each
method, validates pretrained loading and trainable-only checkpoint resume,
then tests proposed pairs. It writes all 35 runs with the official B8/eval-B4,
focal gamma 1.2, Adam/OneCycle, 30-epoch horizon and validation-Accuracy
selection. Only the selected `best_acc.pt` is evaluated on test.

Results are refreshed in the managed 80 GB section of
`docs/now/HUNGPH_LIVE_RESULTS_20GB.md` after each completed run pair.

## Parallel execution plan

Parallel PEFT execution is allowed only after the method-specific solo and
pair admission tests pass. It is not allowed for full fine-tuning.

- The current queue admits at most two PEFT processes; no N=3/4 attempt is
  planned in this run batch.
- Never overlap a full-FT process with another trainer.
- Never run two processes that write the same output directory, PID file,
  checkpoint, or live-table row.
- Assign unique run IDs and capture the exact concurrency profile in metadata.
- All 35 runs use the same R1 data pipeline and worker profile. The current
  target is train NW6/eval NW3 from the measured 16-CPU quota; this is fixed
  across every seed and method. R1 consumes worker-local RNG, so changing NW
  changes the experiment.
- Keep each method paired with the same partner at every seed after its pair
  gate passes. Fall back to serial for all seeds of that pair if any gate fails.
- If either pair fails memory, speed, or stability gates, run every seed of
  that pair serially with the same NW6/EW3 profile.

The coding agent must first collect `nvidia-smi`, `torch.cuda.mem_get_info`,
`nproc`, `nproc --all`, `lscpu`, cgroup `cpu.max`, effective cpuset, RAM,
`ulimit -u`, OMP/MKL settings, and storage information. The worker budget must
be derived from the cgroup quota/cpuset, not from host `nproc --all`.

For N sessions, start with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`,
reserve two main threads per process, and cap train/eval workers using the
formula in `80GB_SERVER_PROTOCOL_20261008.md`. Each exact method needs a short
solo timing/memory probe followed by an N-way probe. Admit N only if:

- summed peak reserved memory is at most 80% of GPU memory;
- no OOM, non-finite values, worker failures, or checkpoint corruption occur;
- CPU/RAM/I/O are not saturated enough to starve the GPU;
- aggregate speedup against the sum of solo wall times is at least
  `max(1.5, 0.75 * N)`;
- no job's median epoch time exceeds `1.50x` its solo median;
- no sustained disk `iowait` or read-latency increase indicates input thrash.

EVP-FFT stays serial unless a dedicated I/O benchmark admits a pair. The queue
tests VPT+LoRA, Adaptformer+DVPT, and Convpass+SSF as two-session candidates;
it does not increase above two sessions in this run batch.

Operationally, an N-process pilot can reduce wall-clock time, but it does not
create a larger batch and it does not make runs statistically independent of
shared hardware contention. The reported method comparison still uses the same
per-run physical batch, worker profile, seed, and validation selection rule.

## Method-specific cautions

- `VPT` is raw prompt tuning; it is not DA-VPT.
- Current DA-VPT rows are DA-VPT-inspired project runs with project protocol
  differences; keep them outside this 80 GB queue and continue them only on
  the 20 GB server if requested.
- `DVPT` and the project generator both use context/prompt ideas, but they are
  not interchangeable implementations.
- `ViaPT/C3` uses the project's PCA/fixed-sampling contract and must retain its
  PCA dimension and KL settings in metadata; it is excluded from this queue.
- Full fine-tuning of ImageNet ViT-L and native 3DINO must use separate model
  builders and separate result rows.
- Do not infer success from a checkpoint alone. A run counts only when its
  test bundle, provenance, validation history, and required diagnostics exist.
- Keep AUC, confusion matrix, F1, reliability, and training-curve requirements
  unchanged from the 20 GB protocol.

## Per-run acceptance checklist

Before counting a run in an aggregate:

1. `command.txt` and `meta.json` identify method, backbone, seed, batch,
   workers, precision, source aggregate, data hash, and pretrained hash.
2. The loader audit proves the intended pretrained branch was used.
3. The validation-selected checkpoint is identified independently of test.
4. `test_evaluation/` contains metrics, predictions/probabilities, confusion
   matrix, and the requested per-class/macro metrics.
5. Training and validation curves, parameter count, peak VRAM, and final
   status are present.
6. The run has no competing process, overwritten checkpoint, or unexplained
   resume from a different source/configuration.

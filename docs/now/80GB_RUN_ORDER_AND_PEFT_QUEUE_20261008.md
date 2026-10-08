# 80GB server run order and PEFT queue - 2026-10-08

## Scope

This queue covers the next borrowed 80 GB GPU server. It adds two scientific
views that are not available from the 20 GB migration:

1. full fine-tuning of native 3DINO ViT-L/24;
2. full fine-tuning of ImageNet-21k ViT-L/16 inflated to 3D.

It also completes the PEFT comparison, including methods that were not run or
currently have fewer than five seeds. The canonical protocol is in
`80GB_SERVER_PROTOCOL_20261008.md`.

The 20 GB results remain the historical anchor. Do not overwrite their output
directories, silently merge their metrics, or treat a native 3DINO PEFT row as
the same method/backbone as an ImageNet ViT-B PEFT row.

All runs in this queue use the `ijepa_r1` data pipeline. The R1 name here
refers to the input normalization/augmentation contract; it does not mean that
the ImageNet ViT-L or native 3DINO backbone was pretrained with I-JEPA.

The following work is deliberately **not** in the 80 GB queue:

- ConvPass and SSF: continue all remaining seeds on the 20 GB server because
  seed 42 already started there;
- DA-VPT and ViaPT/C3 hybrid: skip on the 80 GB server and continue only on the
  20 GB server if another run is later requested;
- the outstanding MobileNet run: close it under the 20 GB/R1 lineage or create
  a separately labelled carryover, but do not silently move it into this queue.

## Current PEFT inventory

The repository currently contains the following PEFT families:

| Method | Paper role | Current code path | Current status relevant to this queue |
|---|---|---|---|
| Raw VPT / VPT-Deep | learned shallow/deep visual prompts | `code/baselines/vpt/` | ViT-B baseline pending; seed 42 pilot first |
| ConvPass | convolutional bypass adapters | `code/baselines/convpass/` and native 3DINO runner | assigned to the 20 GB queue; not repeated here |
| ViT-LoRA | low-rank attention adaptation | `code/baselines/lora/` | ViT-B baseline pending; native 3DINO port is not the same existing entrypoint |
| AdaptFormer | bottleneck adapter in transformer blocks | `code/baselines/adaptformer/` | baseline code exists; no accepted result in the 20 GB table |
| DVPT | prompt-to-image-token/context visual prompting | `code/baselines/dvpt/` | baseline code exists; no accepted result in the 20 GB table |
| SSF | scale-and-shift feature adaptation | `code/baselines/ssf/` and native 3DINO runner | assigned to the 20 GB queue; not repeated here |
| EVP (FFT) | input/frequency visual prompt adaptation | `code/baselines/evp/` | mandatory five-seed queue with `input_type=fft` |
| DA-VPT-inspired | project metric-guided raw VPT | native 3DINO runner, `prompt_mode=davpt` | assigned to the 20 GB queue; not repeated here |
| ViaPT/C3 hybrid | project ViaPT-style PCA/context variant | `code/baselines/densetransformer_3dino/` | assigned to the 20 GB queue; not repeated here |
| EViKO DenseTransformer adapters | project pre/post DenseBus adapters | `code/baselines/densetransformer_3dino/` and `code/eviko_conv/` | project family; report separately from generic PEFT baselines |

The five standard methods in this 80 GB queue are raw VPT, ViT-LoRA,
AdaptFormer, DVPT, and EVP(FFT). ConvPass and SSF remain standard PEFT methods
scientifically, but their runs belong to the 20 GB lineage for this project.

The existing native 3DINO SSF/ConvPass implementations are distinct from the
older ViT-B implementations. Their names must include the backbone, for
example `native_3dino_ssf` versus `vitb_imagenet_ssf`.

## Queue and priority

### P0 - server intake and carryover

1. Resolve and hash the CSV, MRI root/sample, ImageNet ViT-L checkpoint, and
   native 3DINO checkpoint.
2. Run the full-FT code gate described in the 80 GB protocol. The current
   frozen-backbone entrypoints are not sufficient by themselves.
3. Finish or explicitly close the outstanding MobileNet MoCo/downstream run
   under the 20 GB/R1 lineage before claiming that the migration queue is
   complete.

### P1 - full fine-tuning insight runs

Run these serially because they train the large backbone and are the most
important capacity/adaptation controls.

| Order | Run family | Seeds | Rule |
|---:|---|---|---|
| 1 | Native 3DINO ViT-L/24 full fine-tuning | 42, then 43/44/45/46 | seed 42 is the admission/final pilot; continue to five seeds only with the same accepted full-FT implementation |
| 2 | ImageNet-21k ViT-L/16 inflated to 3D full fine-tuning | 42, then 43/44/45/46 | keep separate from native 3DINO; no random fallback and no ViT-B-shaped loader |

The target is five seeds for both families. If the available borrowing window
does not allow that, complete seed 42 and then 43/44 before starting secondary
PEFT work; label a three-seed result as exploratory rather than pretending it
is a five-seed comparison.

Required output names should encode backbone, training mode, protocol, and
seed, for example:

```text
output/server_80gb_20261008/full_ft/3dino_vitl_native_r1_seed42/
output/server_80gb_20261008/full_ft/vitl_imagenet21k_r1_seed42/
```

### P2 - 20GB PEFT continuation (outside this queue)

This stage is intentionally moved out of the 80 GB queue. The 20 GB server has
the seed-42 lineage for native 3DINO SSF and ConvPass, so all remaining seeds
must continue there with the exact accepted source/configuration.

The 80 GB coordinator must not launch these rows. The 20 GB order is:

1. native 3DINO ConvPass, seeds 43/44/45/46;
2. native 3DINO SSF, seeds 43/44/45/46.

These are PEFT controls on native 3DINO, not the ViT-B ImageNet baselines, and
are recorded in the 20 GB results group.

### P3 - ViT-B ImageNet-21k PEFT pilots

Run one seed-42 pilot for every standard baseline that is still missing. Keep
the method defaults already encoded in its source and record all method knobs;
do not tune from test results.

Recommended pilot order:

1. raw VPT-Deep;
2. ViT-LoRA;
3. AdaptFormer;
4. DVPT;
5. EVP with `input_type=fft`.

Use the ImageNet ViT-B/16 checkpoint, not I-JEPA and not native 3DINO, for this
table. ConvPass and SSF are intentionally absent because their seed lineage is
being completed on the 20 GB server.

### P4 - multi-seed PEFT completion

The target seed set for a publishable comparison is `42/43/44/45/46` for raw
VPT, ViT-LoRA, AdaptFormer, DVPT, and EVP(FFT). EVP(FFT) is explicitly a
five-seed requirement; do not leave it as a seed-42 pilot. Seed 42 can count
from P3 only when source, data, pretrained hash, protocol, and
checkpoint-selection rule match the P4 runs.

Complete the groups in this order:

1. EVP(FFT), seeds 43/44/45/46 after its seed-42 pilot is accepted;
2. raw VPT-Deep and ViT-LoRA, seeds 43/44/45/46;
3. AdaptFormer and DVPT, seeds 43/44/45/46.

If compute time is limited, do not distribute one or two extra seeds across
all methods. Complete the most central groups first and report unfinished
groups explicitly as `1/5`, `3/5`, or `4/5`.

### P5 - optional follow-ups

Only after the full-FT anchors and standard ViT-B PEFT controls are stable,
consider:

- native 3DINO LoRA/AdaptFormer/DVPT/EVP ports, if a separate implementation
  audit accepts them;
- new EViKO generator or DenseTransformer variants.

DA-VPT and ViaPT/C3 are not part of this optional 80 GB queue. If they are
revisited, use the 20 GB server and a separate queue document.

Do not call a newly ported method a reproduction until its insertion point,
trainable parameters, initialization, loss, and checkpoint behavior have been
audited against the paper and the existing code.

## Parallel execution plan

Parallel PEFT execution is allowed only in the P3/P4 standard ViT-B pilot and
multi-seed lanes after the 80 GB admission tests pass. It is not allowed for
P1 full fine-tuning.

- Start with two independent PEFT processes on the same GPU; increase to
  three or four only when the N-way admission test passes.
- Never overlap a full-FT process with another trainer.
- Never run two processes that write the same output directory, PID file,
  checkpoint, or live-table row.
- Assign unique run IDs and capture the exact concurrency profile in metadata.
- All runs in one aggregate must use the same R1 data pipeline and the same
  train/eval worker profile. The current R1 augmentation consumes worker-local
  RNG, so changing workers can change the training samples and trajectory.
- Keep final multi-seed confirmation runs serial if the paired profile changes
  the worker count or if concurrency changes CPU/I/O behavior materially.
- If the N PEFT peaks plus a safety margin do not fit comfortably below 80 GB,
  use the largest smaller N that passes, or fall back to serial execution
  without changing the scientific protocol.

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

For EVP-FFT, default to serial because it is I/O-heavy; N>1 needs a dedicated
I/O benchmark. Otherwise the coding agent may use the largest N in `{1,2,3,4}`
that passes all gates. A pack that makes each job two or three times slower is
a failed concurrency experiment, not an optimization.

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

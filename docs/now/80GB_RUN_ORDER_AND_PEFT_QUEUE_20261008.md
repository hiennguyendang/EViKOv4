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

## Current PEFT inventory

The repository currently contains the following PEFT families:

| Method | Paper role | Current code path | Current status relevant to this queue |
|---|---|---|---|
| Raw VPT / VPT-Deep | learned shallow/deep visual prompts | `code/baselines/vpt/` | ViT-B baseline pending; seed 42 pilot first |
| ConvPass | convolutional bypass adapters | `code/baselines/convpass/` | ViT-B baseline pending; native 3DINO ConvPass has seed 42 and needs seed completion |
| ViT-LoRA | low-rank attention adaptation | `code/baselines/lora/` | ViT-B baseline pending; native 3DINO port is not the same existing entrypoint |
| AdaptFormer | bottleneck adapter in transformer blocks | `code/baselines/adaptformer/` | baseline code exists; no accepted result in the 20 GB table |
| DVPT | prompt-to-image-token/context visual prompting | `code/baselines/dvpt/` | baseline code exists; no accepted result in the 20 GB table |
| EVP | input/frequency visual prompt adaptation | `code/baselines/evp/` | baseline code exists; no accepted result in the 20 GB table |
| SSF | scale-and-shift feature adaptation | `code/baselines/ssf/` | ViT-B baseline pending; native 3DINO SSF has seed 42 and needs seed completion |
| DA-VPT-inspired | project metric-guided raw VPT | native 3DINO runner, `prompt_mode=davpt` | project method, not an exact paper reproduction; B2/F1 evidence already has five seeds |
| ViaPT/C3 hybrid | project ViaPT-style PCA/context variant | `code/baselines/densetransformer_3dino/` | project hybrid, not a pure paper reproduction; do not mix with the standard PEFT table |
| EViKO DenseTransformer adapters | project pre/post DenseBus adapters | `code/baselines/densetransformer_3dino/` and `code/eviko_conv/` | project family; report separately from generic PEFT baselines |

The first seven rows are the standard PEFT comparison. The last three rows
are project methods or hybrids and must be reported in separate sections.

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
   before claiming that the 20 GB queue is complete. If it is moved to the
   borrowed server, give it a new server-specific output root and retain its
   R1 data/protocol metadata.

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

### P2 - complete native 3DINO PEFT seed sets

The 20 GB server has one accepted seed for each of native 3DINO SSF and native
3DINO ConvPass. Run seeds 43/44/45/46 with the exact same source/configuration
to complete each five-seed group. If the seed-42 artifact was produced by a
different source aggregate or worker protocol, rerun all five rather than
combining incompatible rows.

Recommended order:

1. native 3DINO ConvPass, seeds 43/44/45/46;
2. native 3DINO SSF, seeds 43/44/45/46.

These are PEFT controls on native 3DINO, not the ViT-B ImageNet baselines.

### P3 - ViT-B ImageNet-21k PEFT pilots

Run one seed-42 pilot for every standard baseline that is still missing. Keep
the method defaults already encoded in its source and record all method knobs;
do not tune from test results.

Recommended pilot order:

1. raw VPT-Deep;
2. ConvPass;
3. ViT-LoRA;
4. SSF;
5. AdaptFormer;
6. DVPT;
7. EVP.

The first four provide the simplest static-prompt, adapter, low-rank, and
scale/shift anchors. AdaptFormer, DVPT, and EVP then add the more specialized
mechanisms. Use the ImageNet ViT-B/16 checkpoint, not I-JEPA and not native
3DINO, for this table.

### P4 - multi-seed PEFT completion

The target seed set for a publishable comparison is `42/43/44/45/46` for each
standard PEFT method. Seed 42 can count from P3 only when source, data,
pretrained hash, protocol, and checkpoint-selection rule match the P4 runs.

Complete the groups in this order:

1. raw VPT-Deep, ConvPass, ViT-LoRA, and SSF;
2. AdaptFormer;
3. DVPT;
4. EVP.

If compute time is limited, do not distribute one or two extra seeds across
all methods. Complete the most central groups first and report unfinished
groups explicitly as `1/5`, `3/5`, or `4/5`.

### P5 - optional project follow-ups

Only after the full-FT anchors and standard PEFT controls are stable, consider:

- additional seeds for the project ViaPT/C3 hybrid;
- native 3DINO LoRA/AdaptFormer/DVPT/EVP ports, if a separate implementation
  audit accepts them;
- new EViKO generator or DenseTransformer variants.

Do not call a newly ported method a reproduction until its insertion point,
trainable parameters, initialization, loss, and checkpoint behavior have been
audited against the paper and the existing code.

## Parallel execution plan

Parallel PEFT execution is allowed only in the P3 pilot lane after the 80 GB
admission tests pass.

- Start with at most two independent PEFT processes on the same GPU.
- Never overlap a full-FT process with another trainer.
- Never run two processes that write the same output directory, PID file,
  checkpoint, or live-table row.
- Assign unique run IDs and capture the exact concurrency profile in metadata.
- Keep final multi-seed confirmation runs serial if concurrency changes worker
  scheduling, CPU contention, or observed memory behavior.
- If two PEFT peaks plus a safety margin do not fit comfortably below 80 GB,
  fall back to serial execution without changing the scientific protocol.

Operationally, a two-process pilot can reduce wall-clock time, but it does not
create a larger batch and it does not make two runs statistically independent
of shared hardware contention. The reported method comparison still uses the
same per-run physical batch, workers, seed, and validation selection rule.

## Method-specific cautions

- `VPT` is raw prompt tuning; it is not DA-VPT.
- Current DA-VPT rows are DA-VPT-inspired project runs with project protocol
  differences; keep them outside the generic paper-baseline table.
- `DVPT` and the project generator both use context/prompt ideas, but they are
  not interchangeable implementations.
- `ViaPT/C3` uses the project's PCA/fixed-sampling contract and must retain its
  PCA dimension and KL settings in metadata.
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

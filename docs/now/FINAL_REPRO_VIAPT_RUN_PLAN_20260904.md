# EViKO / KOA-MRI - final reproducibility and ViaPT run plan

> Date: 2026-09-04
>
> This is the final queue design and implementation contract. It does not
> launch a GPU job by itself. Existing artifacts may be reused only after
> command, source, data, pretrained-weight and protocol hashes match exactly.

## 1. Scope and counting rule

The queue has two purposes:

1. qualify the reproducibility of the current anchors and isolate the source
   of ordinary replay drift;
2. compare faithful ViaPT components, project hybrids, DA-VPT overlays and
   training curricula without changing several factors at once.

The count uses these terms:

- **job**: one process invocation that trains or runs a short model probe;
- **logical slot**: one scientific comparison cell. A slot can reuse an exact
  completed artifact and therefore need zero new GPU jobs;
- **confirmation**: a fresh multi-seed run after an architecture has been
  selected by validation, never by test Accuracy.

### Headline count

| Group | Logical slots | Maximum fresh training jobs | Notes |
|---|---:|---:|---|
| Reproducibility qualification | 26 | 26 | R6-R9, short/full replay jobs |
| ViaPT core queue | 16 | 15 | W3-F1 aliases the clean no-DA winner |
| Generator-shape sensitivity | 2 | 2 | Recommended, not a new ViaPT mechanism |
| Multi-seed confirmation | 9 | 9 | 3 families x seeds 42/43/44 |
| **Total planned program** | **53** | **52** | Before reuse of existing exact artifacts |

The first executable queue therefore contains **44 logical slots**: 26
reproducibility slots, 16 ViaPT slots and 2 generator-shape slots. The final 9
confirmation slots are opened only after the winner passes diagnostics and
reproducibility gates.

Short probes, mutation tests, fixed-input checks and ledger checks below are
required validation tests but are not counted as full model-training slots.

## 2. Invariants

Unless a run explicitly names a factor, keep the following fixed:

- native 3DINO ViT-L/24, `D=1024`, `depth=24`, `heads=16`, `mlp=4096`, full W24;
- frozen backbone; train only the declared adapters, prompts/generator and
  classifier head;
- physical train batch `8`, evaluation batch `4`, BF16 AMP, train workers `8`,
  seed `42` for the one-seed queue;
- 30 epochs, patience `10`, Adam `lr=1e-4`, weight decay `0`, OneCycle max LR
  `3e-4`, `pct_start=.2`, gradient clip `1`, focal gamma `1.2`;
- validation Accuracy chooses the primary checkpoint; validation QWK is
  retained as a second checkpoint. Test is run once after the rule is fixed;
- native 3DINO uses SDPA attention and the declared runtime overlay;
- every completed job writes command, config, source/data/pretrained hashes,
  runtime/GPU information, trainable parameter count, both validation
  checkpoints, test predictions and checkpoint provenance.

The old DA-VPT and Phase 1/2 archives remain historical evidence. They are not
silently merged with this queue when their checkpoint or source hash differs.

## 3. Reproducibility qualification: 26 jobs

These jobs answer whether a result can be operationally reproduced before an
architecture comparison is trusted. They do not rank ViaPT models.

### R6 - current-source operational replay: 8 jobs

Two fresh replicas for each anchor, run serially under the ordinary protocol
and stopped at the declared short horizon (`E1-E10`):

| ID | Model | Pair |
|---|---|---|
| R6-B2-A/B | native 3DINO v3-legacy + DA-VPT B2 | two replicas |
| R6-H0-A/B | native 3DINO head-only, no prompt | two replicas |
| R6-DN-A/B | DenseNet121 control | two replicas |
| R6-G1-A/B | current EViKO context generator G1 | two replicas |

Compare batch indices, augmented inputs, logits, loss components, gradients,
optimizer state and epoch trajectory, not only final metrics.

### R7 - strictness and pre-pass factorial: 8 jobs

Use B2 and stop at E1 so the pre-pass is isolated. Run two replicas for each
cell:

| Strict algorithms | Semantic pre-pass | Jobs |
|---|---|---:|
| off | skip | 2 |
| off | force | 2 |
| on, TF32 off, CUBLAS workspace fixed | skip | 2 |
| on, TF32 off, CUBLAS workspace fixed | force | 2 |

This determines whether a pre-pass changes the RNG/data stream and whether
strict settings suppress the observed ordinary NW8/BF16 drift.

### R8 - checkpoint and resume semantics: 6 jobs

Run B2 and G1 with three paths each:

1. uninterrupted through the short comparison horizon;
2. stop after E1 and save `last.pt`;
3. resume from that checkpoint through the same horizon.

The resumed trajectory must be compared with the uninterrupted trajectory from
E2 onward. Record restored RNG, sampler-generator, worker RNG, optimizer and
scheduler state. A resume that only matches metrics but not state digests is not
qualified as exact.

### R9 - contention and isolation: 4 jobs

Use the same B2 command and short horizon:

- solo A and solo B, each with no companion workload;
- dual A and dual B, launched together with the declared companion workload.

The comparison separates model nondeterminism from GPU, CPU, filesystem and
DataLoader contention. DenseNet gets an additional solo/dual observation from
R6; if its divergence is materially larger, report it as a BN/full-finetuning
effect rather than generalizing from ViT behavior.

### Reproducibility tests not counted as full training slots

These are implementation/diagnostic tests to run before interpreting R6-R9:

- **Manifest and negative controls:** verify that deliberate changes to source,
  label mapping, seed, batch order and TF32 are detected by the comparator;
- **RNG ledger:** dump RNG state after seed, model initialization, loader build,
  pre-pass, batch 0, every epoch and every checkpoint;
- **Fixed-input probe:** no DataLoader, FP32 strict and BF16 strict, with
  forward/backward/optimizer digests;
- **DataLoader matrix:** NW0/NW8, persistent workers on/off, pin-memory
  on/off, prefetch variants and warm/cold cache;
- **Backend matrix:** SDPA backend, TF32, cuDNN and deterministic-algorithm
  settings, each changed separately;
- **Checkpoint round-trip:** save/load immediately after initialization, after
  pre-pass, after batch 0, after E1 and at an E1->E3 resume boundary;
- **Evaluation repeat:** evaluate the same checkpoint twice and compare logits,
  predictions, metrics and per-class artifacts;
- **Gradient/activation binary search:** per-layer digests identify the first
  divergent block instead of blaming the whole training process;
- **Optimizer ledger:** learning rate, scheduler step, gradient clip norm,
  parameter-update norm and parameter-group order at every boundary;
- **Operational tolerance:** after strict qualification, use 3-5 ordinary
  replicas to estimate expected trajectory variance. Ordinary equality is not
  required to claim strict reproducibility.

## 4. Shared ViaPT contract

The faithful ViaPT path and the project hybrids must be named separately.

### 4.1 Faithful layer ordering

The faithful path uses the image-token signal before the transformer as `E0`:

```text
E0 -> Gaussian generator G -> (mu, raw_sigma)
   -> sigma=softplus(raw_sigma)+eps
   -> instance prompt I0 = mu + sigma * fixed_epsilon
   -> layer-0 prompt state Z0

Z(l-1) after MHSA -> train-only PCA Phi_m -> D-m learnable tail
                   -> prompt input Pl -> MHSA -> Zl
```

The generator is called once at layer 0. Later layers do not call the Gaussian
generator and do not receive `E0` directly. They receive only the retained PCA
coordinates of the previous prompt output plus a learnable tail.

The first implementation uses a fixed per-sample epsilon bank for train and
evaluation, so the Gaussian path is stochastic in meaning but deterministic in
replay. The KL term is separate from DA-VPT:

```text
L = L_task + beta_KL * KL(N(mu, sigma^2) || N(0, I))
```

The paper confirms a two-layer convolutional encoder in the main text and a
lightweight MLP encoder in Appendix D, but does not confirm kernel, stride,
padding, channel, activation, normalization or pooling details. Any concrete
encoder below is therefore a project implementation choice, not an exact paper
reproduction.

### 4.2 Default generator implementation

The default project implementation is parameter-matched depthwise-separable
`Conv3d` over the native `10 x 10 x 10` patch grid:

```text
(B,N,D) -> (B,D,10,10,10)
depthwise Conv3d(D,D,k=3,padding=1) -> GELU
pointwise Conv3d(D,2D,k=1)
global average pool -> split (mu, raw_sigma)
```

Average pooling is an explicit control choice, not a claim about the paper.
The two shape-sensitivity slots compare it against:

```text
Conv1d(k=1): (B,N,D) -> (B,D,N) -> tokenwise projection -> mean over N
MLP-only:    token summary -> Linear(D,D/4) -> GELU -> Linear(D,2D)
```

`Conv3d` tests a volumetric locality prior; `Conv1d(k=1)` is a low-assumption
token encoder; MLP tests the Appendix-D interpretation. Do not use
`Conv1d(k>1)` without a separate positional-order ablation because flattening
the 3D grid does not preserve all 3D neighborhoods.

### 4.3 Prompt, PCA and DA rules

- Keep total prompt count `M=5` in the clean ViaPT family. If an instance/domain
  split is used, fix it once in the manifest and keep it across all C1-C3 runs.
- Use train-only PCA with `m=128` as the first native-3DINO setting. Store the
  basis, explained variance, tap point and per-prompt/shared scope.
- `Z_l` means prompt output after MHSA; `P_l` means prompt input before MHSA.
  C2/C3/C4 must retain `Z_l`, not merely retain `P_l`.
- DA-VPT Proxy-Anchor terms act on static semantic `B_l` only. Dynamic
  `B_l + delta_l` is never used as a class proxy.
- F1 has no DA; F2 applies DA to static base only; F3 uses DA for warm-start
  and turns it off after the static phase. Do not mix DA loss and ViaPT KL
  under one generic name.
- C1-C3 do not add cross-attention, DenseBus conditioning or GRU gates. Those
  are separate project hypotheses and belong to C4-C6 or overlays.

## 5. ViaPT core queue: 16 logical slots

All ViaPT core runs use the native 3DINO anchor, `M=5`, the fixed-sample
Gaussian policy where applicable, train-only PCA `m=128`, and E1 two-phase
training unless stated otherwise. The default clean track is no DA.

### Wave 0 - controls: 3 slots

| ID | Configuration | Purpose |
|---|---|---|
| W0-S | static semantic prompt, no generator, no memory | static VPT anchor |
| W0-C0-1P | current DenseBus generator at every layer, one phase | current code baseline |
| W0-C0-2P | same graph with static warm-up then generator | separates training schedule from graph |

Reuse an existing artifact only when it is current-source, validation-selected
and hash-compatible. Otherwise train the control fresh.

### Wave 1 - faithful ViaPT components: 3 slots

| ID | Configuration | Question |
|---|---|---|
| W1-C1 | Gaussian generator at layer 0, no PCA propagation | does instance generation help alone? |
| W1-C2 | no Gaussian generator, PCA propagation only | does retained prompt state help alone? |
| W1-C3 | layer-0 Gaussian generator plus PCA propagation | do the two mechanisms complement each other? |

For W1-C1, layers after layer 0 use independent static prompt parameters. For
W1-C2 and W1-C3, the previous **post-MHSA prompt output** is the state passed
to the next layer.

### Wave 2 - project hybrids: 3 slots

| ID | Configuration | Question |
|---|---|---|
| W2-C4 | DenseBus produces only the layer-specific D-m tail; PCA carries the rest | can task-aware bus replace E0 for the tail? |
| W2-C5-FULL | current DenseBus context plus memory from full `Z(l-1)` output, residual delta over `B_l` | does true prompt memory help while preserving semantic base? |
| W2-C6 | one global Gaussian state `G(E0)` plus local DenseBus delta, no PCA state | is global persistent context enough? |

For W2-C5-FULL:

```text
s_l = R_l(Phi_m(Z(l-1)))
delta_l = G_l([context_l; s_l])
P_l = B_l + update(delta_l)
```

The memory conditions the generator; it is not added directly to `B_l`.

### Wave 3 - overlays on the selected architecture: 7 slots

`W3-F1` is an alias to the selected clean no-DA winner and normally requires
no new training. The remaining cells are conditional on a winner from Waves 1
and 2:

| ID | Configuration | Purpose |
|---|---|---|
| W3-F1 | no DA, selected clean winner | clean anchor; reuse where possible |
| W3-F2 | DA-VPT on static `B_l` only, dynamic branch gets task gradient | semantic metric guidance without corrupting identity |
| W3-F3 | DA-VPT in static warm-up, then turn DA off when dynamic branch opens | warm-start versus persistent DA |
| W3-MF | clean winner + `memory=full_output` | ViaPT-style full prompt state |
| W3-MD | clean winner + `memory=generated_delta` | only patient-conditioned delta as memory |
| W3-3P | E2: DA base -> delta -> memory, 10/10/10 epochs | three-source curriculum |
| W3-3P-off | same E2 schedule, DA off after Phase 1 | separates DA initialization from continued DA |

For W3-MD, save the generator delta before MHSA. Do not estimate it by
subtracting `B_(l-1)` from the post-MHSA output: those tensors are in different
states. W3-MF and W3-MD must use the same context source, update rule, prompt
count, PCA setting and phase schedule.

## 6. Generator-shape sensitivity: 2 extra slots

These are not new ViaPT mechanisms. They test the unresolved implementation
choice in the paper's under-specified generator:

| ID | Change | Control |
|---|---|---|
| V-G1D | W1-C1 with `Conv1d(k=1)` + mean aggregation | same parameter budget and fixed-sample policy |
| V-MLP | W1-C1 with summary + two-layer MLP | same output `(mu,sigma)` and KL |

W1-C1 uses the default `Conv3d` generator. If neither sensitivity run beats
the default within expected one-seed noise, keep `Conv3d` for the full C3/C5
pipeline because it encodes the real volumetric prior without adding a new
claim. If one wins clearly, rerun only the dependent C3/C5 candidate with that
encoder; do not silently switch the generator halfway through a comparison.

## 7. Multi-seed confirmation: 9 slots

After strict replay and architecture diagnostics pass, run the following at
seeds `42`, `43` and `44`:

| Family | Seeds | Count |
|---|---|---:|
| static semantic/no-dynamic anchor | 42/43/44 | 3 |
| selected raw or DA-VPT anchor | 42/43/44 | 3 |
| selected ViaPT architecture/overlay | 42/43/44 | 3 |

Each seed gets one validation-selected checkpoint and one test evaluation.
Report paired predictions, Accuracy, QWK, MAE, macro F1/AUC, calibration and
per-class recall. If DA is not supported by F2/F3 at seed 42, the second family
is the raw/no-DA prompt anchor rather than a forced DA-VPT result.

## 8. Selection gates

1. Do not open ViaPT waves until R6-R8 have complete evidence bundles. R9 can
   follow if server contention remains a concern.
2. Select W1/W2 parents by validation Accuracy, validation QWK and diagnostics;
   test metrics are screening-only and cannot select a parent.
3. Reject a dynamic branch if its update collapses to zero, attention maps
   collapse, or the gain appears only under a changed checkpoint rule.
4. Prefer the simpler architecture when the validation difference is within
   ordinary one-seed replay noise.
5. Open W3-F2/F3 only if the clean winner has a valid static semantic base. Do
   not apply DA loss to the dynamic prompt as a class proxy.
6. Open multi-seed confirmation only for the clean anchor, the best DA/raw
   anchor and the best ViaPT candidate. Do not multi-seed every failed ablation.

## 9. Required ViaPT diagnostics

Every ViaPT job must log:

- `||B_l||`, `||delta_l||`, `||update_l||`, update/base ratio and cosine
  `B_l` versus full prompt, split by layer/prompt/patient;
- Gaussian `mu`, `sigma`, KL, fixed-epsilon policy and sampled prompt norms;
- PCA explained variance, retained dimension, pre/post-PCA norms and cosine or
  CCA between consecutive prompt states;
- memory source, memory norm, memory/base and memory/delta cosine, and the
  candidate difference when memory is zeroed;
- attention entropy/diversity for cross-attention variants, prompt pairwise
  cosine and gate/rho saturation for gated variants;
- task and DA/KL gradient norms routed separately to base, generator, delta
  decoder and adapter;
- static-versus-dynamic prediction disagreement, confidence, calibration,
  novelty quantile and error/per-class breakdown;
- trainable parameter count, peak VRAM and step time.

A large gate or large delta is not evidence that a patient is special. The
claim requires non-collapsed prompts, useful prediction disagreement and a
reasonable relation to novelty, confidence or calibration.

## 10. Implementation prerequisites, before any launch

The future code change must provide:

- a real prompt-output return path after MHSA for C2/C3/C4/C5;
- separate `full_output` and `generated_delta` memory buffers;
- train-only PCA fitting/export and explicit `m=0`/`m=D` endpoint tests;
- phase scheduler with explicit unfreeze times and optimizer-state logging;
- fixed-sample Gaussian reparameterization with reproducible epsilon handling;
- static-only DA proxy routing and separate ViaPT KL accounting;
- run manifest, RNG ledger, state digest and validation-selected checkpoint
  artifacts;
- smoke tests for tensor shapes, finite BF16 forward/backward, no random
  pretrained fallback and no prompt-output discard in propagation modes.

No launcher should be added until these contracts pass a short CPU/synthetic
test and a native-3DINO BF16 batch-1 preflight.

## 11. Shell cleanup performed on 2026-09-04

Deleted stale orchestration scripts that belonged to historical v4, bridge,
baseline-sweep or obsolete decision-4 queues:

```text
code/_archive_sh_old/*.sh
code/baselines/run_all.sh
code/run.sh
code/run_after_3dino_ordinal_detached.sh
code/run_after_ordinal_heads_3dino_decision4.sh
code/run_baselines.sh
code/run_davpt_decision.sh
code/run_davpt_frozen_adapter_followup.sh
code/run_densetransformer_ordinal_pair.sh
code/run_eviko_v4.sh
code/run_hungph_parallel.sh
code/run_queue.sh
code/run_ranked.sh
code/run_resume_dino_v3_c24_ordce.sh
code/run_v3_targeted_ablation.sh
code/run_v3_v4_bridge.sh
code/run_v3legacy_3dino_decision4.sh
code/run_v4x.sh
```

Kept scripts are limited to:

- Phase 1/2 launchers, handoffs and preflight watchers;
- the current DA-VPT W24 sweep and its artifact evaluator;
- reproducibility/audit launchers and their handoffs;
- the audited legacy 3DINO pair needed by the existing reproducibility chain;
- per-model `baselines/*/scripts/train.sh` entrypoints.

No output artifact, Python source, pretrained weight or user-created document
was deleted. The pre-existing deletion of `code/continue_after_3dino.sh` was
preserved.

## 12. Final operational summary

The recommended order is:

```text
R6/R7/R8 -> R9 if needed
        -> W0 -> W1 -> W2
        -> V-G1D/V-MLP sensitivity gate
        -> W3 overlays on one selected winner
        -> 3-seed confirmation
```

The intended scientific comparison is therefore not “DA-VPT versus ViaPT” as
one entangled switch. It is:

```text
static/no-DA
  -> faithful ViaPT generator-only / propagation-only / full
  -> DenseBus hybrids and memory source ablations
  -> DA on static semantic base or DA warm-start/off
  -> multi-seed confirmation
```

## 13. Implementation landed on 2026-09-04

The source and launch surface now implements the queue as follows:

- `code/eviko_conv/ext/viapt.py` contains `GaussianPromptGenerator`,
  `PCAPropagator` and `ViaPTController`. The generator accepts `conv3d`,
  `conv1d` and `mlp`; the default project encoder is depthwise-separable
  `Conv3d` on the `10x10x10` patch grid followed by global average pooling.
- `code/eviko_conv/model.py` passes pre-transformer patch tokens `E0` to the
  controller, retains the prompt output after MHSA, and passes that output or
  the generated delta to the next layer within one forward pass. No hidden
  state is shared across patients or batches.
- `code/eviko_conv/engine.py` fits PCA from a separate, no-worker, train-only
  loader view using layer-0 post-MHSA prompt outputs. It exports
  `viapt_pca.json` and `viapt_pca_state.pt`, adds `beta_KL * KL` to the task
  loss, and stores ViaPT buffers in `last.pt`/`best*.pt`.
- `code/run_final_viapt.sh` exposes every W0-W3 and V-G slot. Use
  `bash code/run_final_viapt.sh --plan` for the command ledger and add
  `--execute` only on the server. Select one slot with `--run W1-C3` or a
  wave with `--wave W2`; `W3-F1` is an alias and intentionally does not train.
- `code/run_final_repro.sh` exposes R6-R9, including the four R7
  strictness/pre-pass cells and the E1-stop/resume paths in R8. It also
  defaults to plan-only mode.
- `code/run_final_confirmation.sh` exposes the final 9 slots (static, raw/DA,
  selected ViaPT at seeds `42/43/44`). It requires the selected ViaPT mode to
  be declared through `EVK_CONFIRM_VIAPT_MODE` and `EVK_CONFIRM_VIAPT_MEMORY`.
- `code/eviko_conv/tests/test_viapt.py` covers generator output contracts,
  fixed sampling, PCA endpoints `m=0/D`, C1-C3 state flow, full-vs-delta
  memory and one-call global C6 state. The local Windows Python environment
  has no PyTorch, so these tests still need to run in the declared MRI runtime.

Implementation choices that must remain explicit in every result bundle:

- The paper does not specify generator kernel/stride/channel/pooling details;
  the Conv3d/Conv1d/MLP choices are project variants, not exact reproduction.
- `memory=full_output` conditions the delta generator through projected
  `Z_(l-1)`; it is not added directly to the semantic base. `generated_delta`
  uses the pre-MHSA delta saved by the controller.
- `C1` and `C3` call the Gaussian generator only at layer 0. `C2` has no
  Gaussian generator. `C4-C6` are explicitly project hybrids.
- The launcher uses fixed Gaussian samples and `beta_KL=1e-4` for generator
  slots; the Python API default is `beta_KL=0` so legacy/off runs are unchanged.
- `--no_vpt_share_up` is included in the new launcher to avoid conflating a
  zero-initialized legacy adapter up-projection with a dead ViaPT decoder.

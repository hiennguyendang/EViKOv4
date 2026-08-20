# EViKO / KOA-MRI — Codex multi-window initialization

> Last audited: **2026-08-20 local time**. This file is the boot context for a
> new chat window. It was written after reading every file in `docs/now/`
> (including the live CSV), `code/PROTOCOL.md`, the main model/generator
> entrypoints, phase launchers/preflights, and the local Phase 1/2 artifacts.
> It is a project handoff, not a replacement for run manifests or source code.

## 1. What this project is

EViKO/KOA-MRI classifies one 3D knee MRI DESS volume into five radiographic KL
grades: `0, 1, 2, 3, 4`. The research question is not merely “which model has
the highest accuracy”; it is to separate the effects of:

- frozen pretrained backbone choice (ImageNet ViT-B/ViT-L versus native 3DINO);
- Conv/CBAM-style pre/post adapters;
- the cross-layer DenseBus and its mixing rule;
- raw VPT / DA-VPT-inspired metric guidance;
- EViKO-v4 context-conditioned prompt generation; and
- focal, CE, and ordinal objective variants.

The intended regime is parameter-efficient fine-tuning: the large ViT/3DINO
backbone is frozen and only adapters, dense weights, prompts/generator and the
classifier head are trained. A CNN baseline is still scientifically important:
DenseNet121 is stronger than the current ViT/PEFT entries in the live table, so
do not make a claim that ViT/3DINO is universally superior to CNNs.

## 2. Dataset and label facts

The validated `hungph` dataset is:

- CSV: `/network-volume/hungph-data/data/unified_xray_mri_label.csv`
- CSV SHA256: `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`
- splits: train `5,698`, validation `815`, test `1,636`;
- MRI root: `/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/`;
- sample NPZ: key `data`, shape `(120,160,160)`, dtype `uint16`;
- train prevalence: KL0 `39.75%`, KL1 `18.18%`, KL2 `26.22%`, KL3 `12.92%`,
  KL4 `2.93%`.

With iid physical batch 8, KL4 is absent in about `78.8%` of batches and all
five grades occur together in only about `7.7%` of batches. `ml_pool=tokens`
repeats one patient label over many patch tokens; it does not create a diverse
patient batch. This is central to interpreting Proxy-Anchor/DA-VPT results.

KL is an ordinal radiograph scale, while MRI contains different structural
signals. Ordinal losses are motivated, but evidence from X-ray KL grading is not
automatic evidence for this MRI pipeline.

## 3. Source-of-truth hierarchy

When documents disagree, use this order:

1. The actual launcher command, run `meta.json`, `command.txt`, logs and output
   artifacts.
2. `code/PROTOCOL.md` and the source entrypoint invoked by that command.
3. `code/update_hungph_results.py` and the generated
   `docs/now/HUNGPH_LIVE_RESULTS.md/.csv`.
4. Design/research documents under `docs/now/`.

`docs/now/PROJECT_STATE.md`, `3DINO_DECISION4_ANALYSIS.md` and the provenance
files contain older snapshots (mostly 2026-07-28 to 2026-08-05). The live table
was generated on 2026-08-14, while `PHASE1_PHASE2_RUN_DESIGN_20260814.md` was
updated through 2026-08-17. The local `output/` tree contains artifacts through
2026-08-17. Always record the timestamp and whether a number came from
validation-selected or test-oracle exploratory selection.

The current live table keeps separate rows for `best_acc.pt` and
`best_kappa.pt`; older exploratory logic selected the row with higher **test**
Accuracy between them. That is useful for screening but is not a valid final
paper protocol. Final reporting must choose the checkpoint using a declared
validation rule, then test once. Never mix metrics from two checkpoints.

## 4. Official protocol and reproducibility

The active protocol is: physical train batch `8` (no gradient accumulation),
evaluation batch `4`, BF16 AMP, train workers `8`, eval workers `4`, seed `42`,
`30` epochs with patience `10`, Adam `lr=1e-4`, weight decay `0`, OneCycleLR
with max LR `3e-4`, `pct_start=.2`, `div_factor=10`, `final_div_factor=1000`,
cosine schedule, gradient clip `1`, focal gamma `1.2`, early stop by validation
Accuracy while retaining best-validation-QWK.

The measured runtime is H100 80GB with MIG `3g.40gb` and an 8-CPU cgroup quota.
Training runs use `/network-volume/hungph-data/mri_venv/bin/python` plus the
`evk_runtime/protocol_site` overlay; the shell's default Python is not the run
environment. Native 3DINO must use SDPA attention; materializing `(B,heads,N,N)`
attention caused the old OOM.

Reproducibility is not bit-exact under the historical protocol: RNG state,
sampler-generator state and worker RNG state are not fully checkpointed, and
strict deterministic algorithms/CUBLAS workspace were historically off. The
2026-08-17 audit found strict controlled replays can be bitwise identical, while
ordinary NW8/BF16 replay can diverge early. Compare commands, source/data/
pretrained hashes, batch indices, augmentation, logits/loss/gradients and
trajectory before blaming concurrency. Do not call naive `4 x batch-8`
accumulation “DA-VPT batch 32”; Proxy-Anchor has a batch-dependent log-sum.

## 5. Model families and exact terminology

### Canonical v3 / DenseTransformer

`code/baselines/densetransformer/src/model.py` is the canonical ViT-B control:
ImageNet-21k ViT-B inflated to 3D, frozen, v3 legacy pre-channel and post-spatial
adapters, two-stage down projection, one Conv3D, legacy activation, adapter
dropout `.3`, all-token dense history, post-dropout bus tap, and a 5-way head.
Its `ordinal_ce` is a softmax CE plus an expected squared-distance penalty with
coefficient 1.0; it is not CORAL or CORN.

### Native 3DINO + v3-legacy wrapper

`code/baselines/densetransformer_3dino/` keeps the v3 adapter/trainer and swaps
only the frozen backbone for native 3DINO ViT-L/24: dim `1024`, depth `24`,
heads `16`, MLP `4096`, LayerScale, no register tokens. The pretrained file is
`/network-volume/hungph-data/pretrained/3dino_vit_weights.pth` with the hash
recorded in `PROJECT_STATE.md`. `window=0` is a sentinel for full detected W24,
not “dense disabled”. This path is the correct pure v3 backbone swap.

### EViKO-v4 core / context VPT

`code/eviko_conv/` is a different implementation: native/InflatedViT backbone,
pre/post `DenseBranch`, configurable DenseBus, adapters, loss/head and optional
VPT/LoRA/etc. It supports attention/mean pooling, pre/post/dual bus context,
shared or private decoder, raw prompts, semantic base prompts, prompt-wise
cross-attention, scalar residual updates and GRU-inspired `gru_no_replace` /
`gru_replace` updates.

Do not merge these names:

1. **Raw DA-VPT-inspired VPT**: in the v3/3DINO wrapper, each block has learned
   raw deep prompts. They are inserted after the block's external `Norm1`, before
   MHSA, then discarded after MHSA. Metric guidance uses static prompt proxies
   and post-MHSA features. This is not an exact reproduction of the DA-VPT
   paper: it uses physical B8, 30 epochs, focal loss, trainable adapters, and
   usually `M=3` or `M=5` rather than the paper's main `M << C` regime.
2. **Context-aware VPT**: in `eviko_conv`, prompts are generated from adapter
   bottleneck buses. The current corrected semantic path keeps a static base
   prompt in D-space, generates only a patient-conditioned correction, uses
   bias-free candidate projections where required, and applies the correction
   before MHSA. The prompt output is still discarded after MHSA.

The design documents recommend semantic base + prompt-wise cross-attention from
pre/channel patch bus, with a gated residual correction. `B` is the semantic
anchor/proxy; `delta` is patient adaptation and must not become the class proxy.
Post/spatial bus is delayed and must be treated as a later aligned-residual
ablation, not assumed beneficial. `rho_l` is allowed only in the ungated
residual control and is one layer-shared scale; do not combine it with another
gate or call it patient specialness. The block diagram specification is
`docs/now/THREE_CONTEXT_VPT_BLOCK_DIAGRAM_SPEC.md`.

Known generator confounds to diagnose rather than assert as facts:

- one `dp=16` context can be too narrow for 1,000 patch tokens and M prompts;
- `P_base` plus a generator bias is non-identifiable;
- zero prompt embeddings do not guarantee exact frozen-MHSA identity;
- pre/post bottlenecks are different latent bases and post context is stale;
- shared/private decoder results can be confounded by zero versus Xavier init;
- bus → generator → MHSA → later bus can be redundant feedback;
- ML gradient through sample features may conflict with task gradient.

## 6. Key measured evidence and caveats

The current live table shows DenseNet121 at about `67.11%` test Accuracy for
best-validation-Accuracy and `67.91%` for best-validation-QWK. The native 3DINO
decision-4 analysis reports, under its exploratory checkpoint rule:

- concat W24 + ordinal-CE: `66.50%` Acc / `80.92%` QWK;
- weighted W24 + ordinal-CE: `64.67%` / `82.68%`;
- weighted W24 + focal: `66.75%` / `82.32%`;
- concat W12 + ordinal-CE: about `65.95%` / `82.79%`.

The practical decision-4 choice is weighted W24 + focal for Accuracy/resource
efficiency, while C12 concat + ordinal is useful as a QWK/class-balance branch.
The result is one-seed exploratory evidence: ordinal effect changes sign with
dense mix, and AUCs are close. The two old v4-core-3DINO rows mislabeled as v3
backbone swaps are `INVALID`; CORAL/CORN runs abandoned around E28 are also
`INVALID` and have no valid test result.

The DA-VPT W24 archive's strongest Accuracy rows are around `67.11%` for
`B2_c050` and `G2_joint_c050`, but the G/H selection was sequential and partly
test-driven. It is a screening signal, not a causal or multi-seed conclusion.

## 7. Actual local Phase 1/2 handoff (artifact snapshot)

Artifact root:

`output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/`

The phase launcher history shows the Phase-1 prefix and generator controls
completed: ViT-B/ViT-L controls, native 3DINO head-only/DA-VPT-only, self-
recency controls, attention-pool pre/both no-base runs, semantic-base Run 9,
cross/pre Run 10, fixed-mean and true-mix follow-ups. Four Phase-2 D1 runs are
complete (`phase2_d1_m3_cls`, `m3_concat`, `m5_cls`, `m5_concat`). Their selector
picked `M=5`, CLS-only by test-best-Accuracy (`66.81%` for `phase2_d1_m5_cls`).

The global selector records the same semantic configuration as the archive
winner `B2_c050`: `M=5`, CLS head, `ml_last_n=1`, `beta=lambda=.05`, native
3DINO W24 weighted v3-legacy. The reduced G chain then chose/ran:

- G1 attention-pool dual-bus true-mix, no-base, private decoder: complete;
  test-best-Accuracy is about `65.40%` in its JSON artifact;
- G2 attention-pool dual-bus true-mix, semantic base + scalar correction:
  only launcher/meta artifacts are present at this snapshot;
- G3 cross-attention dual-bus semantic scalar: partial training log (stops in
  E12), no final test artifact;
- G4 Lite-GRU no-replace: no completed artifact found.

Therefore the context-generator queue is **not complete**. Do not report a G2,
G3 or G4 winner and do not launch a replacement without checking the existing
command/hash/log and asking whether continuation is wanted. At this local
snapshot, the IDE tabs `docs/now/phase2_manifest.tsv` and
`docs/now/phase2_ranked_plan.md` were not present in the filesystem; verify
before relying on them.

## 8. Current research direction

The safe scientific sequence is:

1. freeze the declared backbone/loss/protocol and establish a validation-selected
   anchor;
2. compare static/raw VPT against metric guidance;
3. if DA-VPT remains useful, address B8 class-positive scarcity with a
   class-balanced detached cross-batch memory or an exact two-pass gradient
   cache; never silently change sampler, augmentation and loss together;
4. test context-aware dynamic prompts against a static semantic base with fair
   initialization and diagnostics;
5. only then test post-bus fusion, decoder sharing, stop-gradient and ML
   detachment.

Required generator diagnostics include base/update norms and ratios per
layer/prompt/patient, gate/rho distributions, cross-attention entropy/diversity,
prompt cosine, task/ML gradient norms, novelty/uncertainty and static-vs-dynamic
prediction disagreement. A large gate alone is not evidence that a patient is
“special”.

## 8.1 Additional historical context from `docs/paper/Super-Review.pdf`

The PDF is a presentation dated **2026-08-07**. Treat this section as
historical design context only: launcher commands, run manifests, source code and
artifacts override the slides, and the slide results must not be merged into the
live table or used as final evidence.

- **Lineage and pretraining:** GAViKO/EViKO-v2 pursued patient-specific
  context-aware VPT; the presentation describes v3 as replacing the VPT modules
  with two trainable 3D convolutional adapters around the DenseTransformer.
  3DINO is described as ViT-L 3D pretraining on about 100k medical 3D scans
  (roughly MRI 78%, CT 21%, other 1%) across 10 organs, mostly brain, knee and
  lung. Any gain is confounded by backbone size, native 3D/domain pretraining
  and adapters; ViT-L `d=1024` also makes the trainable up/down adapters much
  larger than the ViT-B controls. Report trainable parameter count explicitly.

- **Patch embedding:** the presentation claims Gaussian slice weighting, with
  more weight near the central slices, improved an older flat-slice comparison
  by about 2 percentage points in both Accuracy and QWK. This is historical
  slide evidence only; verify the exact implementation and run provenance
  before treating it as a causal result.

- **DA-VPT mechanism and old configuration:** the intended metric role is to
  pull prompts toward same-class visual tokens and push them away from other
  classes, while also aligning prompts with the CLS token. The slide workflow
  refreshes a class/centroid semantic mapping with K-means after attention and
  updates it for the next epoch; this is not automatically the same as the
  current v3/3DINO implementation's static prompt proxies. The old “best”
  presentation configuration used `M=3`, mean prompt features from the last
  three layers in the head, ML coefficient `0.05` on the last 3/24 layers, and
  focal loss on lower layers. It also highlights static semantic prompts,
  backbone-sensitive hyperparameters and K-means startup latency as limitations.
  Do not reuse the presentation's v4 result rows (for example the `67.11%`
  Acc / `82.40%` QWK row) as a current or validation-selected claim.

- **Generator failure mode:** the early context-aware generator produced
  prompts independently inside each layer, discarded them after MHSA, and had
  no reusable state or memory passed to later layers/forwards. This explains
  concerns about generator drift and unstable prompts on a small dataset. The
  proposed remedy was to keep a learned semantic base prompt `B` and let the
  generator produce only a patient-conditioned `delta`; the slide's intended
  separation is that `B` learns class semantics through focal/ML objectives and
  `delta` carries patient-specific variation. Verify gradient routing in code
  rather than assuming the base is detached.

- **Pooling versus prompt-wise context:** the older attention-pool design
  compresses context to one vector and linearly expands it into `M` prompts.
  That can make the prompts share nearly the same spatial distribution and is
  poorly matched to a base prompt whose class geometry was learned with ML.
  Prompt-wise cross-attention is motivated as producing one context vector per
  base prompt, preserving both patient context and prompt-specific spatial
  structure. A learned scalar `z` is a simple residual control, but it cannot
  adapt itself from downstream behavior; record it as a control/ablation, not
  as proof of context awareness.

- **Lite-GRU interpretation:** the intended mapping is base vector as old state,
  cross-attention context as candidate, Reset Gate controlling how much base
  enters the candidate, and Update Gate scaling the residual before forming the
  final prompt. The presentation also notes that the current pipeline has no
  persistent hidden state across layers: each layer has its own base prompt.
  Therefore the proposed Lite-GRU is a GRU-inspired two-gate residual update,
  not a recurrent GRU with true cross-layer memory. The historical experiment
  order was to compare prompt-wise cross-attention plus one scalar against
  attention-pool first, then apply Lite-GRU only after that comparison.

## 9. Working rules for future chat windows

- Start with this file, `docs/now/README.md`, then the relevant current handoff;
  use `rg --files` because IDE tabs can refer to deleted/moved files.
- Before changing code, inspect `git status --short` and preserve all existing
  user changes. This workspace is intentionally dirty; do not use reset/clean or
  delete run artifacts.
- For a new run, require a complete command, config/source/data/pretrained hash,
  preflight admission, checkpoint provenance, and separate test artifacts.
- Never use the stale CORAL/CORN watcher
  `code/run_after_ordinal_heads_3dino_decision4.sh`.
- Never call `--mode ordinal` an ordinal loss. Check the actual loss/head code.
- Never call v4-core 3DINO a pure v3 backbone swap.
- Never choose architecture or checkpoint from test metrics for a final claim;
  clearly label legacy test-oracle numbers as exploratory.
- Do not infer that an old plan is an active queue. Check output markers,
  `meta.json`, `command.txt`, logs and process identity first.
- Do not make destructive changes or start detached GPU jobs unless the user has
  asked for that operation. Read-only diagnosis is always safe.

## 10. Useful paths

- Protocol: `code/PROTOCOL.md`
- Generated live results: `docs/now/HUNGPH_LIVE_RESULTS.md` and `.csv`
- Overall handoff: `docs/now/PROJECT_STATE.md`
- Phase queue design: `docs/now/PHASE1_PHASE2_RUN_DESIGN_20260814.md`
- DA-VPT provenance: `docs/now/DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`
- Native 3DINO model: `code/baselines/densetransformer_3dino/src/model.py`
- Native 3DINO trainer: `code/baselines/densetransformer_3dino/train.py`
- Context VPT generator: `code/eviko_conv/ext/vpt.py`
- Context VPT model/trainer: `code/eviko_conv/model.py`, `code/eviko_conv/train.py`
- Phase launchers: `code/run_phase1_continuous.sh`,
  `code/run_phase1_generator_extension.sh`, `code/run_phase2_continuous.sh`,
  `code/run_phase2_priority_g3_direct.sh`
- Artifact root: `output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/`

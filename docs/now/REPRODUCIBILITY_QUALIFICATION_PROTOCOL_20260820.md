# Reproducibility qualification protocol: evidence before model selection

Updated: **2026-08-20**

This protocol turns the reconciliation note into an executable scientific
gate. Its purpose is not merely to get two close validation accuracies. It is
to establish an evidence chain that lets a future researcher recreate a run,
locate the first divergent operation if that recreation fails, and distinguish
runtime repeatability from a model effect. No leaderboard comparison, model
selection or new architecture factorial may be treated as confirmatory until
the relevant tier below is qualified.

This document applies separately to the native-3DINO v3 wrapper,
EViKO-v4-core and DenseNet121. A successful test in one family does not prove
the other family reproducible.

## 1. Claims and qualification states

Four claims must never be collapsed into one word, “reproducible”.

| Claim | Required evidence | Current state |
|---|---|---|
| Exact fresh replay | Same immutable inputs and command give identical batch trace, checkpoint semantics and prediction bytes. | Only EViKO G1 has a partial strict E1 indication; it must be rerun with the strengthened comparator. |
| Exact interruption/resume | A run stopped at a checkpoint and restarted yields the uninterrupted continuation exactly. | **Unqualified** for both code paths. Existing worker-RNG design does not support claiming NW8 exact resume. |
| Operational repeatability | The declared production configuration remains within predeclared numerical/statistical bounds under ordinary use. | **Unqualified**. B2 and no-prompt weighted control already drifted at non-strict E1. |
| Scientific replication | A validation-selected effect persists across independent seeds. | **Unqualified**. All current architecture decisions are one-seed exploratory evidence. |

The qualification label for every run must be one of:

- `Q0 archival`: historical artifact only; source/config/input identity is not proven.
- `Q1 forensic`: exact immutable manifest and trace exist, but fresh strict replay is not yet passed.
- `Q2 exact-fresh`: two fresh strict runs pass all equality checks through the declared horizon.
- `Q3 exact-resume`: Q2 plus interruption/resume identity at the declared checkpoint.
- `Q4 scientific`: Q3 anchor plus predeclared multi-seed analysis.

Historical results without a complete per-file source manifest, data manifest,
pretrained hash and exact launch command remain Q0. They may be cited as
historical screening observations but cannot decide the final architecture or
checkpoint. If historical B2 cannot be reconstructed exactly, it should be
retired from selection rather than “approximately reproduced”.

## 2. Non-negotiable evidence bundle

Each new candidate and every audit arm writes an immutable `run_manifest.json`
before model construction. The manifest is copied into the run directory and
included in any archival export. It contains:

1. Git commit, `git diff --binary` patch (or an explicit clean-tree assertion),
   complete SHA256 inventory for executed Python/shell files and the import
   overlay; the command after shell expansion; and the working directory.
2. Python executable and SHA256, Python/package lock (`pip freeze`), Torch,
   CUDA runtime, cuDNN, TorchIO, NumPy, compiler/driver versions, relevant
   environment variables and determinism flags.
3. GPU UUID, MIG profile, PCI bus, VBIOS/driver, clocks/power mode where
   visible, CPU model/cgroup quotas, RAM, OS/kernel/container digest, and a
   timestamped process/GPU occupancy snapshot at start and end.
4. CSV SHA256 plus a sorted `(relative_path, size, SHA256)` NPZ inventory. A
   sampled inventory is not sufficient for a final reconstruction. The
   train/validation/test row IDs, class counts and data-root resolution are
   stored separately.
5. Pretrained-file SHA256, model construction/config JSON, initial trainable
   state digest, optimizer/scheduler configuration, and the validation-only
   checkpoint-selection rule.

The manifest must be written atomically. Any missing field is a failed
preflight, not a field to reconstruct after metrics exist.

## 3. Canonical comparison rule

Do not compare `torch.save` file bytes. Serialization can vary without model
variation. Instead compare a canonical semantic digest and structured diff for
all of the following at the required checkpoints:

- every model tensor, including non-trainable buffers when present;
- optimizer state and parameter-group order;
- scheduler state;
- training/early-stop state and metrics histories;
- global Python, NumPy, CPU Torch and all CUDA RNG states;
- sampler/DataLoader generator state, epoch counter and deterministic
  augmentation state;
- semantic pre-pass/cache content and DA-VPT mapping state; and
- ordered validation logits/probabilities/predictions and labels.

`code/compare_checkpoint_semantics.py` now compares the full loaded checkpoint
semantically. A strict audit must call it on `last.pt`; matching a rounded log
line is necessary but never sufficient. The first unequal field, tensor and
maximum absolute difference are retained as the divergence location.

## 4. Test matrix and acceptance criteria

Tests execute serially while a reproducibility audit has exclusive GPU and CPU
quota. They use `epochs=30` with `--stop_after_epoch` for a short diagnostic;
they do not silently change the OneCycle horizon. All fresh A/B tests use
different output directories and no `--resume`.

| ID | Question isolated | Design | Pass condition / next action |
|---|---|---|---|
| R0 | Is the experiment identifiable? | Build the full evidence bundle and independent verifier; hash source before and after the arm. | Every required hash and config matches. Otherwise Q0 only; fix provenance before compute. |
| R1 | Is initialization deterministic? | Construct each family twice with fixed seed, no data load; compare trainable and frozen state semantics. Repeat after semantic pre-pass construction. | Exact. Failure localizes import order/default/init side effect. |
| R2 | Is data content stable? | Verify all NPZ hashes, shapes, dtypes and CSV row/path mapping; run raw decode twice. | Exact decoded tensor hashes and split membership. Any mismatch blocks all later tests. |
| R3 | Is augmentation/order deterministic? | For E1 record ordered sample ID, label, worker ID, raw tensor digest and post-augmentation tensor digest for every sample. Compare NW0 A/B, NW8 A/B, and NW0 vs NW8. | A/B exact within each fixed configuration. NW0/NW8 may intentionally differ only if protocol says so; they are different protocols, never pooled. |
| R4 | Is the model deterministic given fixed input? | Save the exact augmented E1 batches and run one forward/backward/optimizer step twice for FP32 then BF16, with no DataLoader. Capture logits, task/ML components, gradients before/after clipping and complete checkpoint digest. | Exact strict A/B. Failure is model/kernel/AMP, not data loading. |
| R5 | Which CUDA control matters? | Starting from R4, factorially add deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG`, TF32-off, cuDNN deterministic/benchmark-off, then BF16/FP32. Run A/B for every arm. | Identify the minimum passing strict envelope; unsupported deterministic op is a documented block, never downgraded silently. |
| R6 | Does full E1 reproduce? | For each family: two fresh strict E1 replays at the official B8/NW8/BF16 setting. Compare R3 trace, batch-0 tensors and gradients, E1 `last.pt` semantic digest and ordered validation predictions. | All exact. Run this for B2 DA-VPT, weighted no-prompt 3DINO, G1/current context path, and DenseNet121—not one representative only. |
| R7 | Is semantic pre-pass a confound? | B2-only 2x2: skip/force pre-pass × strict/non-strict, two fresh replicates per cell; preserve initial state and trace. | Strict skip and strict force must each reproduce internally. Compare cells as a deliberate implementation difference, not stochasticity. |
| R8 | Is resume exact? | From an E1 checkpoint, run uninterrupted E1→E3 and separately restart from the same E1 checkpoint to E3. Compare trace and checkpoint semantics after E2/E3. Test NW0 before NW8. | Exact at NW0 before attempting NW8. If NW8 fails, label resume non-exact and do not use resume trajectories as continuity evidence. |
| R9 | Does concurrency change the run? | With the Q2 fresh command, run solo A/B then dual A/B with a fixed declared companion workload and cgroup/GPU snapshot. | Exact within each arm; dual must equal solo for an “infrastructure-independent” claim. Otherwise production is single-job only. |
| R10 | Is hardware/driver portability established? | Repeat R4 and R6 after cold process restart; then on each permitted MIG slice/host/driver image, without changing any input hash. | Strict equality on same hardware; cross-hardware result is reported as bounded numerical/statistical portability, never promised bitwise equality without evidence. |
| R11 | Is the architecture effect real? | Only after Q3, predeclare primary validation metric/checkpoint rule and repeat the frozen anchor, raw VPT and DA-VPT (and any intended winner) across at least seeds 42/43/44. Test once per seed. | Report seed-wise paired deltas, CIs and failures; choose no winner from test-oracle rows. |

R0–R8 are a debugging ladder: stop at the first failure and inspect the first
trace divergence. Do not launch R9–R11 to average away an unexplained R0–R8
failure.

## 5. Required instrumentation before R3/R8

Current loaders return `(tensor, label)` only and use stochastic TorchIO inside
workers. Metrics cannot tell whether divergence began in sampler order,
augmentation, CUDA or optimization. Before R3, add an audit-only data wrapper
that emits a stable sample ID and writes per-sample hashes without retaining
volumes in the normal run artifact. Its trace row contains:

```text
epoch, split, batch_index, position, sample_id, label, worker_id,
raw_sha256, augmented_sha256
```

For R4, persist the first N post-augmentation CPU tensors and labels as an
input fixture and record their digest. The fixture is an audit artifact, never
a substitute for the normal training pipeline.

For exact resume, the current worker-stream RNG scheme is insufficient under
persistent NW8 workers: restarting workers does not restore their positions in
the augmentation random stream. There are two honest solutions:

1. qualify exact resume only with `num_workers=0`; or
2. change the training dataset to derive augmentation randomness from a stable
   `(base_seed, epoch, sample_id, augmentation_version)` seed, expose the
   epoch to workers via shared state, and checkpoint that epoch/state.

Option 2 is required before claiming exact NW8 resume. It must first pass R3,
then R8; changing it creates a new protocol lineage and cannot be mixed with
historical rows.

The baseline checkpoint path currently lacks an all-RNG restore contract, and
EViKO only restores global RNG, not worker progression. Treat both as
non-exact-resume until R8 passes. Checkpoint code must fail loudly when an
exact-resume mode is requested but required sampler/augmentation state is
absent.

## 6. Family-specific controls

### Native 3DINO v3 wrapper

Run R6/R7 for both B2 DA-VPT and the identical weighted focal control with
`prompt_mode none`. The latter answers whether ML/prompts are necessary for a
failure. Record class membership per physical B8 batch, prompt-to-class
mapping, semantic pre-pass representations, raw prompt state, ML components
and task/ML-to-prompt/adapter gradient norms. Do not call four B8 updates a
virtual B32 test.

### EViKO-v4 core

Run R6 for the exact G1 configuration and for the selected semantic-base
configuration only after it has a complete command/artifact. Record generator
base/delta/gate or rho diagnostics, cross-attention entropy, and static versus
dynamic prompt outputs in the batch trace. G2/G3/G4 have incomplete artifacts
at this snapshot and are not candidate anchors.

### DenseNet121

DenseNet needs its own R1–R10. In addition record every BatchNorm running mean
and variance in checkpoint semantics and train/eval mode. The historical
cross-server logs are not an A/B replay and cannot diagnose GPU, BatchNorm or
data-loader causes. Start from an NW0 one-step test, then NW8 full E1, then
solo/dual. Do not use a frozen-3DINO result to clear DenseNet.

## 7. Decision gate for historical results and future runs

1. Freeze the current tree in a commit and retain the historical output tree
   read-only. No old result is deleted.
2. Perform R0–R6 first for the three minimum anchors: B2, weighted no-prompt
   3DINO and DenseNet121. G1 strict is useful but cannot substitute for B2 or
   DenseNet.
3. If a family passes R6, label only a current-source fresh run Q2. Its
   historical rows remain Q0/Q1 unless their original exact manifest also
   matches. If it fails R6, quarantine every architecture comparison in that
   family from selection; repair/localize with R1–R5, then rerun the minimal
   validation-selected anchor set from scratch.
4. Pass R8 before any resumed run contributes a trajectory or checkpoint to a
   comparison. If R8 fails at NW8, either use uninterrupted production runs or
   implement deterministic per-sample augmentation and requalify.
5. Only Q3 candidates enter R11. A candidate which is strong but cannot pass
   Q3 is an exploratory method result, not the final model.
6. A full restart is required if R0–R6 cannot be passed after a bounded root
   cause investigation, or if immutable source/data/pretrained identity for
   the chosen historical anchor cannot be established. Restart from a tagged,
   clean commit and publish the new lineage rather than blending old and new
   tables.

The first scientifically defensible “strongest model” is consequently the
best validation-selected Q4 model, not the highest legacy test number. This
order may cost compute now, but prevents every later architectural decision
from resting on an unmeasured runtime perturbation.

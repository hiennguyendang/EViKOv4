# EViKO / KOA-MRI - 20GB migration decision

> Date: 2026-09-17 local time
>
> Scope: one GPU training process at a time, with the current source tree and
> the official protocol. This note assumes "20GB" means GPU VRAM, not system
> RAM or disk space.

## Decision

The 20GB machine is sufficient for the current **native 3DINO** model family,
including the v3-legacy adapter, raw/DA-VPT, current EViKO context VPT and the
new ViaPT variants, provided that native 3DINO uses SDPA attention and the
physical batch remains 8. The exact final ViaPT variants still need one
machine-local BF16 B8 preflight before a full run because no completed
`final_viapt_20260904` artifact exists yet.

The 20GB machine is **not** sufficient for the ImageNet-inflated ViT-L/24
controls at the official physical batch 8. Those controls measured about
26-27GB at B8, so they must be marked blocked on this machine rather than
silently changing batch size or using gradient accumulation.

Running one job at a time is the correct operational policy for this machine.
It removes GPU contention, but it does not make a 20GB run scientifically
identical to an old 40GB run. Record `concurrency=solo`, GPU slice, CPU quota,
runtime and source/data/pretrained hashes in every run manifest.

### Decision update: simplify replay tests

For this migration, do not require the full R1-R8 replay matrix before the
scientific rerun. The new environment will rerun the valid branches from
scratch and repeat the important branches across seeds, which is more useful
for the intended evidence than spending the migration budget on a separate
full replay audit. Keep only the startup gate, contract tests and model
admission smokes as mandatory. Retain R1-R8 as optional debugging tools for a
specific divergence, backend issue, or failed resume; R9 remains inapplicable
because it violates the solo-process constraint.

## Evidence

| Model family | B8 peak evidence | 20GB decision |
|---|---:|---|
| DenseNet121 | 14.80GB reserved | PASS |
| ViT-B / PEFT | about 12.90GB in the official table; 13.34GB in the ViT-B artifact | PASS |
| Native 3DINO ViT-L/24 + SDPA | 8.03GB official; 8.16GB current G1 preflight; 8.51GB older raw-ML run | PASS, pending exact ViaPT stress preflight |
| ImageNet-21k ViT-L/24 inflated to 3D | 26.18GB B8 preflight allocation; 27.33GB training reserved peak | BLOCKED at official B8 |
| Swin-Tiny / SuPreM | already failed OOM in the live table | BLOCKED; not a 20GB migration candidate |

The documented 20GB slice limit is about 21.1GB. The strongest local native
3DINO evidence is `output/server_20gb/eviko_v4/v4x_vpt_raw_ml/test_metrics.json`,
which records B8, `grad_accum=1`, BF16 AMP and 8.51GB reserved. The newer
native-3DINO preflight also records 8.16GB reserved for the attention-pool
context shape. These are strong capacity signals, but the exact final ViaPT
command must still be smoke-tested after migration.

The ImageNet ViT-L result is not a contradiction: it is a different backbone
path from native 3DINO even though both are ViT-L-sized. The exact preflight
log is `output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/preflight/vitl_orig_in21k_w24/preflight.log`.

## Protocol that must remain fixed

For the one-seed queue, keep all of the following unless a run is explicitly
declared as a new ablation:

- native 3DINO ViT-L/24: `D=1024`, `depth=24`, `heads=16`, `mlp=4096`, full W24;
- for native 3DINO, EViKO and PEFT rows: frozen backbone; train only the
  declared adapter, prompt/generator and head. Full-finetuning rows explicitly
  train their entire backbone by definition and are not silently converted to
  linear probes;
- physical train batch `8`, evaluation batch `4`, `grad_accum=1` and effective batch `8`;
- BF16 AMP, not FP16 and not an unannounced FP32 fallback;
- train `num_workers=8`, validation/test workers `4`, seed `42`;
- `30` epochs, patience `10`, Adam `lr=1e-4`, weight decay `0`;
- OneCycleLR: max LR `3e-4`, `pct_start=.2`, `div_factor=10`,
  `final_div_factor=1000`, cosine, stepped per optimizer step;
- gradient clip `1`, focal gamma `1.2`, five KL classes `0..4`;
- early stopping by validation Accuracy while retaining the best-validation-QWK
  checkpoint;
- choose the reported checkpoint using a declared validation rule, then test
  once; never choose a final checkpoint from test Accuracy/QWK;
- native 3DINO attention remains `F.scaled_dot_product_attention`; never restore
  the materialized `(B, heads, N, N)` attention;
- keep the declared CSV, split column, MRI root, pretrained checkpoint and
  source/runtime hashes unchanged;
- for DA-VPT/Proxy-Anchor, never replace the physical B8 with naive
  accumulation. The batch-dependent metric loss is not preserved by splitting
  B8 into micro-batches.

Important implementation warning: `code/eviko_conv/run_config.py` still has
legacy defaults `num_workers=16` and `amp=False`. The official values are passed
by `code/run_final_viapt.sh` (and by `code/run_final_repro.sh` only when an
optional replay audit is opened); do not launch a bare `python -m eviko_conv.train`
and assume its defaults are the protocol.

## Server prerequisites expected by the current code

The following is the minimum server shape expected by the current repository.
It is an operational prerequisite, not a claim that every pending model has
already been implemented or admitted on 20GB.

### Repository and runtime

- Linux with Bash and the usual GNU utilities used by the startup checker:
  `awk`, `cmp`, `date`, `find`, `grep`, `mkdir`, `ps`, `sha256sum`, `sort`,
  `tee` and `xargs`.
- The repository root must contain `code/`, including `code/baselines/` and
  `code/eviko_conv/`. The process must run from that repository, or use an
  equivalent `EVK_ROOT`.
- The declared interpreter is Python `3.10.12` in
  `/network-volume/hungph-data/mri_venv/bin/python` on the historical server.
  A new server may use another absolute path, but it must be recorded in the
  run manifest and assigned to `EVK_PYTHON`.
- The external runtime overlay
  `/network-volume/hungph-data/evk_runtime/protocol_site` must exist and be
  included in `PYTHONPATH` before the repository paths. If this overlay is not
  available on the new server, stop and check with me before running a
  scientific job; do not silently substitute a different runtime.

The declared core software stack is:

- PyTorch `2.3.1+cu121`, torchvision `0.18.1+cu121`, torchaudio
  `2.3.1+cu121`;
- CUDA 12.1 runtime and cuDNN 8.9.2;
- `torchio==0.21.0`, `einops==0.8.1`, `focal-loss-torch==0.1.2`;
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `Pillow`;
- `matplotlib`, `seaborn`, `tqdm`;
- `pytest` for the contract tests.

The short dependency list is in `code/baselines/requirements.txt`; the full
environment snapshot is `code/baselines/requirements-lock.txt`. Install the
CUDA PyTorch wheels first using the cu121 index, then install the short list.
Use the lock only when an exact environment reconstruction is required.

### GPU and process resources

- One CUDA GPU visible to the process, with roughly `18-23 GiB` reported by
  PyTorch and BF16 support. The intended machine is a roughly 20GB MIG slice.
- Native 3DINO must use SDPA attention. A materialized attention tensor of
  shape `(B, heads, N, N)` is not admissible.
- Only one training process at a time. Before launch, no stale Python/train/
  watcher/master process and no competing GPU process may remain.
- The historical CPU cgroup quota is `cpu.max=800000 100000` (8 CPUs). A
  different quota can work operationally, but must be recorded and must not be
  presented as the same protocol condition.
- The code writes checkpoints, logs, plots, predictions and manifests under
  the output root. The server therefore needs writable persistent storage;
  the code does not provide a fixed disk-size requirement, so free space must
  be checked before a multi-seed queue.

### Persistent run lifecycle and terminal independence (2026-09-29)

Every 20GB training job, queue controller and results watcher must run as a
server-side process that is independent of the local computer, IDE terminal,
SSH connection and tool session. A foreground command launched through a
temporary terminal/session does **not** satisfy this requirement, even if its
working directory and output files are on `/network-volume`.

- Launch the queue/controller detached on the server (or under a persistent
  server supervisor such as `systemd`/a scheduler). Detach its session, send
  stdin to `/dev/null`, and redirect stdout/stderr to log files on persistent
  storage. The controller must write a PID file and durable state transitions.
- The controller and trainer must remain alive if the local computer sleeps or
  shuts down, the IDE closes, or SSH/tool connectivity ends. Confirm this after
  launch by checking the PID, process state/session and changing log/checkpoint
  timestamps from a new server command session.
- Keep queue state, PID files, stdout/stderr, provenance and checkpoints under
  the run's server output root. A waiting next-stage controller is also a
  detached server process; it must check the preceding stage's durable
  `COMPLETE` state and the shared `GPU_TRAIN.lock` before starting training.
- Before any launch, verify there is no live trainer/controller for the same
  run and no competing GPU trainer. After a disconnect, inspect process state,
  latest log timestamp, latest immutable checkpoint, global step and OOM
  counters; do not infer completion or failure from an IDE window disappearing.
- If the trainer stopped between checkpoints, preserve its original stdout and
  step log, resume only from a validated immutable checkpoint, discard the
  incomplete epoch's log rows from the canonical history, and replay that
  epoch. Record the interruption, checkpoint hash, resume command and archived
  partial logs in provenance. Never overwrite the only copy of interruption
  evidence.
- Detachment protects against a **local** disconnect or shutdown. A reboot,
  termination of the remote server/container, or loss of its storage is a
  separate failure: surviving those requires a server supervisor or scheduler
  configured to restart from the latest validated checkpoint.

The 2026-09-28 MoCo continuation was mistakenly started in a tool-managed
foreground session. It stopped after partial total E66 when that session ended;
the valid completed E65 checkpoint and archived log are being used for recovery.
This is an operational correction to the launcher, not a change to model,
dataset, batch size or training horizon.

### Dataset files and schema

The active dataset is expected to contain:

- a CSV with columns `mri_path`, `kl_grade` and `subset`, where split values
  are `train`, `val` and `test`;
- an MRI root containing the paths referenced by `mri_path`;
- each MRI file as an NPZ with key `data`, shape `(120,160,160)` and dtype
  `uint16`.

The historical paths are:

```text
CSV:       /network-volume/hungph-data/data/unified_xray_mri_label.csv
MRI root:  /network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/
```

The expected CSV SHA256 is
`b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`.
The path may change on a new server, but the content and hash must be checked
before running. A different hash requires an explicit decision, not a silent
path substitution.

### Pretrained files by run family

| Run family | Server file required | Current status |
|---|---|---|
| Native 3DINO, EViKO, ViaPT | `3dino_vit_weights.pth` | Required; expected SHA256 `b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c` |
| ViT-B ImageNet-21k and its PEFT rows | `vit_base_patch16_224_in21k.pth` | Required; pass the resolved path explicitly; the old baseline default points to `/network-volume/hieupt-data` |
| I-JEPA rows | `mri_vit_base_R1_flip-3_ep300.pth.tar` (canonical original; `.pth` is byte-identical) | Verified on this server; SHA256 `94af6cf8f0cc864620c09912a66ed2cc9582d40a6d5de3edc961386e740a6c80`; nested `target_encoder` branch, 149 keys, patch-only ViT-B `D=768`, `12` blocks, `1,000` tokens |
| ResNet18, DenseNet121 and other CNN full-FT rows | No pretrained file in the current baseline path | Train from the declared initialization used by that baseline; verify the launcher before running |

The I-JEPA checkpoint is loaded explicitly by `baselines/ijepa`. The migration
runner uses the nested `target_encoder` branch, strips only the checkpoint's
`module.` prefix, and requires a strict 149-key match. The original `.pth.tar`
and extracted `.pth` have the same SHA256 and are interchangeable. The
downstream implementation keeps I-JEPA's patch-only/no-CLS architecture and
uses mean pooling after the final LayerNorm; it does not add a synthetic CLS
token. DA-VPT therefore logs its CLS metric component as not applicable and
uses the patch/global mean component only.

### Path and import rules

On a new server, set these machine-specific variables rather than editing
source files:

```bash
export EVK_ROOT=/path/to/EViKO
export EVK_PYTHON=/path/to/mri_venv/bin/python
export EVK_PROTOCOL_SITE=/path/to/evk_runtime/protocol_site
export EVK_CSV=/path/to/unified_xray_mri_label.csv
export EVK_DATA_ROOT=/path/to/MRI_Numpy/
export EVK_DINO=/path/to/3dino_vit_weights.pth
export PYTHONPATH="$EVK_PROTOCOL_SITE:$EVK_ROOT/code:$EVK_ROOT/code/baselines"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
```

Every baseline command must explicitly pass `--csv_path`, `--data_root`,
`--pretrained_path` where applicable, and `--out_dir`. The baseline defaults in
`code/baselines/common/config.py` and `code/eviko_conv/run_config.py` still
contain the old `/network-volume/hieupt-data` tree. Do not rely on those
defaults on the new server.

The startup checker currently validates the native 3DINO checkpoint, but it
does not validate the ViT-B ImageNet-21k or I-JEPA files. Those two checkpoint
paths and hashes must be checked manually before their respective runs and
recorded in the run manifest. If any data path, model path, checkpoint hash or
checkpoint identity is unclear, ask before launching the run.

## Startup gate on every machine boot

Set the machine-specific paths, then run these checks before starting a real
job. The commands below are for the declared Linux runtime, not the local
Windows shell.

```bash
export EVK_ROOT=/network-volume/hungph-data/evk
export EVK_PYTHON=/network-volume/hungph-data/mri_venv/bin/python
export EVK_PROTOCOL_SITE=/network-volume/hungph-data/evk_runtime/protocol_site
export EVK_CSV=/network-volume/hungph-data/data/unified_xray_mri_label.csv
export EVK_DATA_ROOT=/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/
export EVK_DINO=/network-volume/hungph-data/pretrained/3dino_vit_weights.pth
cd "$EVK_ROOT/code"
```

1. Confirm the runtime, GPU capacity, BF16 support and CPU quota:

```bash
env PYTHONPATH="$EVK_PROTOCOL_SITE:$EVK_ROOT/code:$EVK_ROOT/code/baselines" \
  "$EVK_PYTHON" -c 'import torch; p=torch.cuda.get_device_properties(0); print({"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":p.name,"vram_gib":round(p.total_memory/2**30,2),"bf16":torch.cuda.is_bf16_supported()})'
cat /sys/fs/cgroup/cpu.max
```

Expected: a roughly 20GB GPU slice, BF16 support, and the declared CPU quota
`800000 100000` when using the historical server quota. If the quota differs,
record it; do not silently claim the same execution condition.

2. Confirm that no old training master or competing GPU process is alive:

```bash
ps -eo pid,ppid,stat,cmd | rg 'python|train|eviko|run_final|watcher|master'
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader
```

An empty result is preferred. MIG may restrict `nvidia-smi`; if so, inspect the
process list and the launcher/output logs instead. Do not start a new job when
an old master is still present.

3. Verify inputs and source before each run:

```bash
sha256sum "$EVK_CSV" "$EVK_DINO"
cd "$EVK_ROOT"
{
  find code -type f \( -name '*.py' -o -name '*.sh' \) \
    -not -path '*/__pycache__/*' -not -name 'check_20gb_startup.sh' -print0
  printf '%s\0' code/PROTOCOL.md
} | sort -z | xargs -0 sha256sum > /tmp/eviko_source.sha256
```

The CSV hash must be
`b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`.
The current native 3DINO checkpoint hash recorded by the preflight artifacts is
`b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`.
The startup script also compares the complete code/protocol fingerprint with
the current snapshot aggregate
`188ef2cfbd8bca25ae6a27d10fc0ce11434c99d2b520f454adc2d9acf3eccab7`.
Compare the source list with the exact parent/anchor artifact, not merely with
the name of the repository directory. If source changes are intentional, set
`EVK_EXPECTED_SOURCE_AGGREGATE` explicitly and record the new aggregate in the
run manifest; do not bypass the mismatch silently.

4. Print the exact command plan and inspect it before execution:

```bash
bash code/run_final_viapt.sh --plan --run W2-C5-FULL
```

The plan must visibly contain `--train_bs 8`, `--eval_bs 4`,
`--num_workers 8`, `--epochs 30`, `--lr 1e-4`, `--max_lr 3e-4`,
`--weight_decay 0`, `--focal_gamma 1.2`, `--seed 42` and `--amp`.

## BF16 memory and integration tests

Run these after moving to the 20GB machine, and repeat them after a source,
driver, PyTorch, pretrained-weight or container change.

1. Run the local contract tests in the declared runtime:

```bash
PYTHONPATH="$EVK_PROTOCOL_SITE:$EVK_ROOT/code:$EVK_ROOT/code/baselines" \
  "$EVK_PYTHON" -m pytest -q \
  eviko_conv/tests/test_viapt.py \
  eviko_conv/tests/test_dense.py \
  baselines/densetransformer_3dino/tests/test_davpt_w24.py
```

2. Check native 3DINO loading and identity-at-initialization:

```bash
PYTHONPATH="$EVK_PROTOCOL_SITE:$EVK_ROOT/code:$EVK_ROOT/code/baselines" \
  "$EVK_PYTHON" -m eviko_conv.smoke_3dino --pretrained_path "$EVK_DINO"
```

3. Check the memory-heavy native 3DINO path with a real BF16 forward,
backward, optimizer step and checkpoint round-trip at physical B8:

```bash
PYTHONPATH="$EVK_PROTOCOL_SITE:$EVK_ROOT/code:$EVK_ROOT/code/baselines" \
  "$EVK_PYTHON" baselines/densetransformer_3dino/tests/smoke_davpt_w24.py \
  --pretrained_path "$EVK_DINO" --batch 8
```

4. Before the first full ViaPT run on the 20GB machine, generate the exact
command for `W2-C5-FULL` (or the selected `W3` stress variant), keep
`--epochs 30`, add only `--stop_after_epoch 1`, and use a fresh temporary
output directory. This checks the actual final ViaPT controller, PCA path,
BF16 B8 training and peak VRAM. It is an infrastructure admission test, not a
reported scientific result. The run is admitted only if it completes without
OOM/non-finite values, loads the pretrained checkpoint without random fallback,
and leaves at least about 2GB below the device limit.

Do not use the ImageNet ViT-L preflight as a reason to change the official
protocol. On a 20GB machine its expected B8 result is BLOCKED; that family must
be excluded, moved to a larger GPU, or declared as a different batch-size
ablation.

## ViaPT implementation contract (2026-09-18)

The ViaPT controller was corrected against `docs/paper/ViaPT.pdf` before any
new ViaPT scientific run is accepted:

- total prompts are `p=5`; `lambda=3` are image-conditioned instance prompts
  and `p-lambda=2` are learned dataset-level prompts;
- the generator predicts one `(mu, sigma)` pair in `R^D` per image, samples
  the same Gaussian distribution `lambda` times, and concatenates those
  samples with the two dataset-level prompts at layer 0;
- `--viapt_sample_mode fixed` uses random reparameterized samples during
  training and the paper's fixed `[lambda,D]` noise bank during evaluation;
  the bank is broadcast to every image and is independent of batch size/order;
- the main inference protocol uses fixed sampling. The paper's optional
  five-round probability average is not required for this queue;
- `m=128` PCA is fit on train-only layer-0 post-MHSA prompt outputs. For later
  layers, the PCA coordinates are concatenated with randomly initialized
  learnable `D-m` tails (`trunc_normal`, std `0.02`); layer 0 has no tail;
- PCA state and the prompt split are written to `viapt_pca.json`, `meta.json`
  and the run checkpoint provenance.

The implementation is in `code/eviko_conv/ext/viapt.py`; the new
`--viapt_instance_prompts 3` value is threaded through the model, factory,
training metadata, visualization rebuild and `code/run_final_viapt.sh`.
Existing ViaPT artifacts created before this correction must not be treated as
reproductions of the corrected method. Before launching, check the actual
CSV/data/checkpoint paths, file hashes, checkpoint metadata and the generated
command on the new server; if any path or checkpoint identity is uncertain,
stop and ask before running a scientific job.

Local verification of this change on 2026-09-18 passed Python compilation,
`bash -n` for both launch/check scripts, and `git diff --check`. The ViaPT
pytest module could not be collected on the Windows workspace because its
default Python has no `torch`; it must be run once with the server's declared
`mri_venv` interpreter before the first scientific ViaPT run.

## Simplified migration verification

Because the new environment will regenerate the valid scientific runs from
fresh directories and repeat the important families across seeds, the full
R1-R8 forensic replay suite is **not a migration prerequisite**. Running it
would consume GPU time without replacing the required fresh experiments.

Keep only this mandatory verification sequence:

1. On every boot, run `bash code/check_20gb_startup.sh`.
2. After the first migration or any code/driver/PyTorch/pretrained change, run
   `bash code/check_20gb_startup.sh --viapt-smoke`.
3. After installing or changing the environment, run the three contract
   `pytest` targets in the section above once.
4. Run one fresh smoke for native 3DINO loader/identity and one real BF16
   physical-B8 forward/backward/optimizer/checkpoint smoke; the startup script
   already performs these in its default mode.
5. Start the actual scientific rerun only after the gate passes.

The detailed R1-R8 suite remains available only when a concrete problem needs
investigation: unexplained divergence, failed checkpoint resume, changed
backend behavior, or a paper claim of bitwise exact reproducibility. In that
case, run the smallest relevant test first, preferably on one model and one
short horizon, rather than launching the whole audit matrix.

Do **not** run `--group R9` on this machine: the R9 implementation intentionally
launches `dual_a` and `dual_b` concurrently. Record
`R9=not applicable; concurrency=solo`.

For a full scientific run, use a fresh run ID/output directory and launch one
slot only:

```bash
bash code/run_final_viapt.sh --execute --run W1-C3
```

The launcher processes its list serially, writes `command.txt`, hashes and
logs, and skips a completed `test_metrics.json` unless explicitly overridden.
After completion, verify `meta.json` has the protocol values above and that
`test_metrics.json` reports test metrics from the declared validation-selected
checkpoint. Never replace this with test-oracle selection.

## New-environment rerun policy

When the project moves to a new machine, container, Python environment,
PyTorch/CUDA build, pretrained file or source snapshot, old numbers are
historical until the new environment passes the startup gate and the relevant
run is repeated. Do not mix a new-environment result into the old live table
when its hashes or runtime condition differ.

The quick gate is implemented at `code/check_20gb_startup.sh`. On every boot,
run it before launching training:

```bash
bash code/check_20gb_startup.sh
```

After the first migration, and after any source/runtime/pretrained change, run
the exact ViaPT admission probe as well:

```bash
bash code/check_20gb_startup.sh --viapt-smoke
```

The script records a timestamped report under
`$EVK_ROOT/output/startup_checks/`, checks the roughly 20GB GPU, BF16, CPU
quota, stale processes, CSV/checkpoint hashes, complete code fingerprint,
source-level invariants and the active ViaPT launcher plan, then runs the native
3DINO BF16 physical-B8 smoke with an allocation-headroom check. It fails
closed. `--viapt-smoke` adds a one-epoch `W2-C5-FULL` probe with the official
30-epoch scheduler horizon; this is an admission test, not a paper result.

### Rerun from scratch

The new environment should rerun the valid scientific program from fresh
directories, not resume partial old artifacts. The order is:

1. **Environment qualification:** pass `check_20gb_startup.sh`, run the
   contract tests and the two model smoke paths. R1-R8 are optional diagnostics,
   not mandatory migration jobs. R9 is not applicable under the one-process
   policy because its dual arm intentionally launches two jobs.
2. **User-locked scientific queue:** follow the explicit NOW/PENDING inventory
   in the next section. This supersedes the broader historical exploratory
   queue below.
3. **Validation and confirmation:** after the NOW queue and required
   diagnostics, open PENDING branches in their listed order. Use fresh output
   directories for every seed and one test evaluation per completed seed.

This means all valid results intended for the final paper table are regenerated
under the new environment. Invalid/abandoned CORAL/CORN runs, the already-OOM
Swin-Tiny run, old test-oracle rows and incomplete G2/G3/G4 artifacts are not
scientific targets for rerun unless a separate archival replication is wanted.

### Runs that need multiple seeds

The user-locked seed policy is exact for the named runs below. A missing seed
means seed `42`.

| Priority | Run family | Why it needs multiple seeds |
|---|---|---|
| P0 | DenseNet121, seeds `42/43/44/45/46` | highest current result; establishes the CNN ceiling/comparator |
| P0 | native 3DINO v3-legacy weighted W24 + focal | main native-3DINO Accuracy anchor |
| P0 | selected static/no-dynamic anchor | separates prompt/context gains from initialization noise |
| P0 | selected ViaPT architecture | only multi-seed evidence can support a dynamic-prompt claim |
| P1 | selected raw/DA-VPT anchor | tests whether the metric-guidance result survives seed and validation selection |
| P1 | ViT-B/DenseTransformer PEFT anchor | establishes the ImageNet-pretrained PEFT baseline against native 3DINO |

The final selected contribution may use three seeds unless its queue entry
explicitly requires five. Do not spend multi-seed budget on invalid, incomplete
or already-OOM branches before the NOW queue is complete.

Every seed must keep the same data, source/pretrained hashes, physical B8,
BF16, worker count, optimizer/scheduler, checkpoint rule and solo execution
condition. Report mean/std and paired predictions across seeds; do not pool
test samples from different checkpoints or select a seed by test performance.

### User-locked rerun inventory and order (2026-09-19)

This is the controlling queue for the new environment. `NOW` means run before
opening the corresponding `PENDING` family. `PENDING` is not an instruction to
launch early. All rows use the official protocol unless the row explicitly
declares a model-specific ablation.

#### Full fine-tuning

| Status | Run | Seeds |
|---|---|---|
| NOW | ResNet18 (2015) | `42` |
| NOW | DenseNet121 (2017) | `42/43/44/45/46` |
| PENDING | ViT-B (2021) | `42` |
| PENDING | MobileNetV2 (2018) | `42` |
| PENDING | EfficientNet-B0 (2019) | `42` |
| PENDING | VPT (2022) | `42` |

#### PEFT

| Status | Run | Seeds |
|---|---|---|
| NOW | ConvPass (2022), ViT-B ImageNet-21k | `42` |
| NOW | ViT-LoRA (2023), ViT-B ImageNet-21k | `42` |
| PENDING | AdaptFormer (2022) | `42` |
| PENDING | DVPT (2025) | `42` |
| PENDING | EVP (2023) | `42` |
| PENDING | SSF (2022) | `42` |

#### Ours - NOW

| Status | Run | Seeds |
|---|---|---|
| NOW | Old / EViKO-v3 | `42` |
| NOW | New / DenseTransformer | `42/43/44` |
| NOW | I-JEPA linear probe | `42` |
| NOW | I-JEPA + DenseBus Concat | `42/43/44` |
| NOW (user amendment 2026-09-20) | I-JEPA + DenseBus Weighted Sum | `42/43/44` |
| NOW | I-JEPA + DenseBus Concat + DA-VPT `B2_c050` | `42` |
| NOW (user amendment 2026-09-20) | I-JEPA no-adapter + DA-VPT `B2_c050` | `42` |
| NOW | 3DINO + DenseBus Weighted Sum | `42/43/44/45/46` |
| NOW | 3DINO + DenseBus Weighted Sum + DA-VPT `B2_c050` | `42/43/44` |
| NOW | 3DINO linear probe | `42` |
| NOW | 3DINO + DenseBus Concat | `42` |

#### Effective execution order after the user amendment (2026-09-20)

The category tables above define the inventory. The following cross-family order
is the execution order requested by the user; it supersedes the previous
cross-family ordering while preserving each row's declared protocol and seeds.

| Order | Run | Seeds |
|---:|---|---|
| 1 | ResNet18 (2015) | `42` |
| 2 | DenseNet121 (2017) | `42/43/44/45/46` |
| 3 | I-JEPA linear probe | `42` |
| 4 | I-JEPA + DenseBus Concat | `42/43/44` |
| 5 | I-JEPA + DenseBus Weighted Sum | `42/43/44` |
| 6 | I-JEPA + DenseBus Concat + DA-VPT `B2_c050` | `42` |
| 7 | I-JEPA no-adapter + DA-VPT `B2_c050` | `42` |
| 8 | 3DINO + DenseBus Weighted Sum | `42/43/44/45/46` |
| 9 | 3DINO + DenseBus Weighted Sum + DA-VPT `B2_c050` | `42/43/44` |
| 10 | ConvPass (2022), ViT-B ImageNet-21k | `42` |
| 11 | ViT-LoRA (2023), ViT-B ImageNet-21k | `42` |
| 12 | Old / EViKO-v3 | `42` |
| 13 | New / DenseTransformer | `42/43/44` |
| 14 | 3DINO linear probe | `42` |
| 15 | 3DINO + DenseBus Concat | `42` |

For the rows after DenseNet121, execution is round-robin by model family. The
exact order is:

| Round | Runs, in order |
|---:|---|
| 1 | I-JEPA linear probe `42`; I-JEPA + DenseBus Concat `42`; I-JEPA + DenseBus Weighted Sum `42`; I-JEPA + DenseBus Concat + DA-VPT `B2_c050` `42`; I-JEPA no-adapter + DA-VPT `B2_c050` `42`; 3DINO + DenseBus Weighted Sum `42`; 3DINO + DenseBus Weighted Sum + DA-VPT `B2_c050` `42` |
| 2 | I-JEPA + DenseBus Concat `43`; I-JEPA + DenseBus Weighted Sum `43`; 3DINO + DenseBus Weighted Sum `43`; 3DINO + DenseBus Weighted Sum + DA-VPT `B2_c050` `43` |
| 3 | I-JEPA + DenseBus Concat `44`; I-JEPA + DenseBus Weighted Sum `44`; 3DINO + DenseBus Weighted Sum `44`; 3DINO + DenseBus Weighted Sum + DA-VPT `B2_c050` `44` |
| 4 | 3DINO + DenseBus Weighted Sum `45` |
| 5 | 3DINO + DenseBus Weighted Sum `46` |

#### Ours - PENDING

| Status | Run | Seeds |
|---|---|---|
| PENDING | 3DINO + DenseBus Weighted Sum + DA-VPT `E1_ml_last3_c050` | `42/43/44` |
| PENDING | 3DINO + DenseBus Weighted Sum + DA-VPT `G2_joint_c050` | `42/43/44` |
| PENDING | DenseTransformer + DA-VPT above winner | `42/43/44` |
| PENDING | ViT-B no-adapter + DA-VPT above winner | `42` |
| PENDING | 3DINO no-adapter + DA-VPT above winner | `42` |
| PENDING | I-JEPA + DenseBus Concat + DA-VPT above winner | `42/43/44` |
| PENDING (superseded by user amendment) | I-JEPA no-adapter + DA-VPT above winner | `42` |
| PENDING | 3DINO no-adapter + ViaPT | `42` |
| PENDING | 3DINO no-adapter + Generator | `42` |

For every `above winner` row, resolve `B2`, `G2` or `E1` according to the
user-defined mean test Accuracy over the three corresponding seeds. `M=5` is
the prompt count and is not the meaning of `G2`.

The I-JEPA checkpoint is a separate pretrained model. Its expected filename
may be `mri_vit_base_R1_flip-3_ep300.pth`, likely alongside the 3DINO and
ViT-B ImageNet checkpoints, but this is only a candidate path. On the new
server, check the resolved data root, CSV, MRI root, every pretrained path and
their hashes; if identity or location is uncertain, ask before launching.

For terminology, `DenseBus Concat` means the DenseBus `dense_mix=concat`
configuration, not concatenation in the prompt head. The old EViKO-v3 row and
new DenseTransformer row must retain their declared historical patch-inflation
and adapter-path differences; do not silently substitute one implementation
for the other.

The path-specific identity is: Old / EViKO-v3 uses the legacy replicated
patch-kernel inflation and old CONCAT-window path; New / DenseTransformer uses
the center-weighted Gaussian patch inflation and canonical new path. ConvPass,
ViT-LoRA and the pending VPT-2022 row use ViT-B ImageNet-21k; VPT-2022 is the
raw VPT-Deep control and does not use DenseBus.

The final `3DINO no-adapter + Generator` row is still a design-pending
project hybrid: Deep-VPT base prompts, a shallow/DVPT-style image-token seed,
paired Lite-GRU conditioning, and ViaPT-style PCA propagation. Its separate
design decisions are recorded in section G; do not launch the row from a
generic ViaPT command.

The pending `3DINO no-adapter + ViaPT` row must record `PCA=128` and
`KL beta=0.01`. The main inference policy is the paper-supported fixed-sample
policy; five-round probability averaging is optional and must be declared if
used. The current `code/run_final_viapt.sh` has slot-specific KL values
(`0`/`1e-4`) and is therefore not, by itself, the final command for this row.
Create and inspect a dedicated command after resolving the no-adapter design.

## Audit note for the startup script

The script was syntax-checked with `bash -n` and exercised in a local dry run
without GPU/data access. The dry run correctly failed on missing server inputs,
CUDA/BF16 and cgroup quota, while passing the source fingerprint and launcher
plan checks. It does not launch a scientific run in `--skip-smoke` mode.

The process check records `processes.txt` and only treats a matching training
runtime/orchestrator command as stale; unrelated system Python services are not
enough to block startup. The source fingerprint excludes the checker itself,
includes all Python/shell code plus `code/PROTOCOL.md`, and currently resolves
to the aggregate recorded above. Any intentional source change must update the
expected aggregate explicitly and be recorded with the new run hashes.

Recommended use:

```bash
# Every boot, before any GPU launch.
bash code/check_20gb_startup.sh

# First migration, or after changing code, CUDA/PyTorch, driver or weights.
bash code/check_20gb_startup.sh --viapt-smoke
```

CLI behavior is deliberate:

- no flag: run the complete startup gate plus native 3DINO BF16 B8 smoke;
- `--skip-smoke`: skip model forward/backward smoke only; this is useful for a
  faster gate when smoke was run separately, but is not an admission to launch
  training;
- `--viapt-smoke`: add the one-epoch exact ViaPT W2-C5-FULL admission probe;
- the gate rejects a launcher plan that introduces `--grad_accum > 1`; an
  omitted flag is accepted only because the checked code default is `1`;
- exit code `0`: no hard failure; exit code `1`: do not launch; exit code `2`:
  invalid usage or missing root;
- set `EVK_ROOT`, `EVK_PYTHON`, `EVK_PROTOCOL_SITE`, `EVK_CSV`,
  `EVK_DATA_ROOT`, `EVK_DINO` and `EVK_STARTUP_OUT` for a new machine rather
  than editing the checker; use `EVK_ALLOW_CPU_QUOTA_MISMATCH=1` only when the
  different quota is intentionally recorded in the run manifest.

For the baseline folders, do not trust the legacy defaults in
`code/baselines/common/config.py`: they still point to an older
`/network-volume/hieupt-data` tree. Pass the migration CSV, MRI root,
pretrained path and output directory explicitly in every baseline command, and
save the fully expanded command in that run's `command.txt`.

The startup gate is necessary but not sufficient for scientific reproducibility:
after migration, run the contract tests and the two model smoke paths, then
regenerate the declared runs from fresh output directories. Do not run R9 on a
solo machine.

## Expanded rerun inventory

The migration means that every result intended for the final comparison table
must be regenerated under the new environment. The old result remains a
historical reference until its replacement passes the same validation-only
selection and artifact checks. Use a new output root such as
`output/migration_20gb_20260917/`; do not overwrite the old server output.

### A. Environment and reproducibility qualification

Run these before opening the scientific queue:

| Item | What to run | Required interpretation |
|---|---|---|
| Startup gate | `bash code/check_20gb_startup.sh` | Must pass before a GPU launch. |
| First-migration admission | `bash code/check_20gb_startup.sh --viapt-smoke` | Native B8 and exact W2-C5-FULL probe must finish without OOM/non-finite values and retain headroom. |
| Contract tests | The three `pytest` targets in the test section | All tests pass in the declared runtime; run once after environment changes. |
| Native loader smoke | `python -m eviko_conv.smoke_3dino ...` | Pretrained keys, architecture and identity-at-init pass. |
| Native B8 smoke | `smoke_davpt_w24.py --batch 8` | BF16 forward/backward/optimizer/checkpoint pass with VRAM headroom. |
| ViaPT admission | `bash code/check_20gb_startup.sh --viapt-smoke` | Exact one-epoch W2-C5-FULL path passes; not a paper result. |
| R1-R8 | Optional `run_final_repro.sh` groups | Use only for a concrete divergence/resume/backend investigation. |
| R9 | Do not run on the 20GB machine | It intentionally starts two concurrent arms and violates `concurrency=solo`. |

If an optional replay audit is opened, it remains a diagnostic job rather than
a final paper result. Compare state digests, batch order, augmented inputs,
logits/probabilities, loss components, gradients, optimizer/scheduler state,
RNG ledger, checkpoint semantics and ordered validation predictions. Rounded
epoch metrics alone are insufficient.

### B. CNN anchors

The user-locked order is `ResNet18` and `DenseNet121` first. `MobileNetV2` and
`EfficientNet-B0` remain PENDING and must not be moved into the NOW queue just
because they are valid CNNs.

- `ResNet18`: NOW, seed `42`.
- `DenseNet121`: NOW, seeds `42/43/44/45/46`; it is the mandatory strongest
  CNN comparator.
- `MobileNetV2`: PENDING, seed `42` when opened.
- `EfficientNet-B0`: PENDING, seed `42` when opened.

All use five KL classes, the same split and data root, physical B8, eval B4,
BF16 AMP, NW8/NW4 and fresh output directories.

### C. ViT-B and PEFT anchors

The user-locked order is:

- NOW: ConvPass and ViT-LoRA, both using ViT-B ImageNet-21k.
- PENDING: ViT-B full fine-tuning, VPT (2022), AdaptFormer, DVPT, EVP and
  SSF.
- Ours rows are controlled by the separate inventory above; do not move them
  into this PEFT list merely because they use a ViT backbone.

The ViT-B family is a separate comparison from native 3DINO. Do not transfer
prompts, checkpoints or trainable-parameter counts between them. Run the
multi-seed repeat for the canonical DenseTransformer PEFT anchor if the paper
claims an advantage over the native backbone or over CNNs.

### D. Native 3DINO backbone anchors

These are the main native-3DINO controls and should be rerun before any
dynamic-prompt claim:

1. head-only native 3DINO: frozen backbone and classifier head only;
2. v3-legacy adapter, full W24, weighted sum, focal loss;
3. v3-legacy adapter, full W24, weighted sum, ordinal-CE, if the loss
   interaction is part of the analysis;
4. v3-legacy adapter, concat W24, ordinal-CE, if the dense-mix interaction is
   part of the analysis;
5. W12 concat ordinal-CE, only if the W12/W24 conclusion is reported;
6. the selected raw VPT/no-ML control;
7. the selected raw/DA-VPT anchor with static proxy routing.

The primary P0 native anchor is weighted W24 + focal. In the user-locked
inventory, the `3DINO + DenseBus Weighted Sum` row is repeated at
`42/43/44/45/46`. The historical `B2_c050`, `G2_joint_c050` and related rows
remain configuration-selection evidence; recreate current-source runs under
the explicit inventory before making a final claim.

### E. Current context and ViaPT branch

Do not resume the incomplete historical G2/G3/G4 artifacts. Recreate the
current branch in dependency order:

| Wave | Run IDs | Question |
|---|---|---|
| W0 controls | `W0-S`, `W0-C0-1P`, `W0-C0-2P` | Static semantic prompt versus current generator and training schedule. |
| W1 faithful components | `W1-C1`, `W1-C2`, `W1-C3` | Gaussian generation, PCA prompt propagation and their combination. |
| W2 project hybrids | `W2-C4`, `W2-C5-FULL`, `W2-C6` | DenseBus tail, full post-MHSA prompt memory and global state. |
| W3 selected overlays | `W3-F1`, `W3-F2`, `W3-F3`, `W3-MF`, `W3-MD`, `W3-3P`, `W3-3P-off` | Clean winner, static-base DA, warm-start DA, memory source and curriculum. |
| Generator shape | `V-G1D`, `V-MLP` | Conv3D versus tokenwise Conv1D and MLP implementation sensitivity. |

`W3-F1` is normally an alias to the selected clean winner, not a second
scientific run. Open W3 only after W0-W2 have complete artifacts and the
parent is selected from validation metrics and diagnostics. The final ViaPT
candidate is P0 and requires seeds `42/43/44`; use five seeds if the result is
the central contribution.

For every ViaPT candidate, keep `M=5`, train-only PCA `m=128`, fixed-sample
policy, static-only DA proxy routing and the declared memory source. Do not
combine `full_output` and `generated_delta` under one run name.

### F. Explicitly excluded from the 20GB rerun queue

- ImageNet-inflated ViT-L/24 at official B8: blocked by approximately 26-27GB
  peak; move it to a larger GPU or declare a separate batch-size ablation.
- Swin-Tiny/SuPreM: already OOM and not a useful migration candidate.
- CORAL/CORN runs abandoned around E28: invalid historical artifacts.
- The two old rows labeled as v3 3DINO but actually run on v4-core: invalid
  pure-backbone-swap evidence.
- Partial or launcher-only historical G2/G3/G4 context artifacts: not winners
  and not resume targets.
- Any result selected only because it had the best test Accuracy among several
  checkpoints: retain as exploratory history, but regenerate for final claims.

### G. Pending final branch: 3DINO no-adapter + image-token Lite-GRU

This section records a design proposal from the 2026-09-19 discussion. It is
not yet an accepted scientific run specification. Confirm the open choices
below before changing code or launching the run.

The intended ablation removes both pre/post adapter blocks completely. The
frozen native 3DINO backbone is still used, but the prompt generator receives
the initial patch image tokens instead of either DenseBus. The current code
cannot run this branch directly: `use_adapter=False` currently disables
context-VPT and the existing cross generator expects adapter bottleneck
tokens. A separate `image_tokens` context route is therefore required.

Recommended main design:

1. Use VPT-Deep insertion at all 24 native 3DINO blocks, with `M=5` prompts
   and a learned per-layer base `B_l` in the backbone space `D=1024`.
2. Let `E0 = patch_embed(image)` with shape `[B, 1000, 1024]` be the fixed
   generator context at every layer. Use patch tokens only; do not use CLS or
   later transformer outputs in the main branch. This matches the image-token
   input idea in ViaPT and avoids a generator-to-backbone feedback loop.
3. For every prompt, use prompt-wise cross-attention from `B_l` to `E0`:
   `q=Wq(B_l)`, `K=Wk(E0)`, `V=Wv(E0)`,
   `c=softmax(q K^T / sqrt(r)) V`, with a small internal dimension `r`.
4. Apply the project Lite-GRU update in no-replace form. In plain notation,
   `reset=sigmoid(Wr([Wb(B_l); c]))`,
   `candidate=tanh(Wd([reset * Wb(B_l); c]))`,
   `delta=U(candidate)`, `z=sigmoid(Wz([Wb(B_l); c]))`, and
   `P_l = B_l + z * delta`. The base remains the semantic anchor and the
   update gate only controls the patient-conditioned correction.
5. Use a private generator projection `U: r -> D`; do not reuse an adapter
   up-projection because no adapter exists in this branch. Insert `P_l` before
   MHSA and discard prompt outputs after MHSA, as in the existing VPT path.
6. Train only the prompt bases, image-token generator and classifier head;
   keep the native 3DINO backbone frozen. The clean endpoint should use the
   official task loss only. Adding DA-VPT metric loss would be a separate
   generator-plus-metric ablation, not the pure generator result.

Interpretation of Lite-GRU: this is a GRU-inspired gated residual, not a full
recurrent GRU. There is no hidden state passed from layer `l` to `l+1`; the
base prompt is the old semantic state, image-token cross-attention supplies
the candidate information, the reset gate controls how much base information
enters the candidate, and the update gate controls how much correction is
added. The project standard for this branch is `gru_no_replace`; the
replace-form is a separate ablation because it can suppress the base anchor.

Paper boundary conditions:

- DA-VPT motivates static prompt semantics and optional metric guidance; it
  does not define this generator.
- DVPT motivates prompt-to-image-token cross-attention and residual feature
  adaptation, but its bottleneck branch is not reproduced after removing the
  adapters.
- ViaPT motivates using the initial image tokens `E0` as generator input. Its
  Gaussian sampling and PCA propagation should not be silently combined with
  Lite-GRU in this final branch, because that would change multiple mechanisms
  at once.

Before implementation, confirm whether the main run is indeed fixed `E0` plus
classifier-only, or whether you want current-layer tokens and/or DA-VPT metric
loss as an explicit additional ablation. The exact native 3DINO checkpoint,
CSV, MRI root and output root must also be checked on the new server before
any run; paths may differ even when file contents are unchanged.

#### G.1 Refined proposal: shallow instance seed + deep base + Lite-GRU

The 2026-09-19 refinement separates the two prompt roles instead of making the
base prompt attend directly to all image tokens at every layer:

1. Keep a normal Deep-VPT-style base bank `B_l` with five prompts per layer in
   `D=1024`. DA-VPT ML guidance may be enabled for this base bank as an
   explicit variant; the instance branch is not a class proxy.
2. Build five image-conditioned instance seed prompts from the initial image
   tokens `E0` using a shallow-VPT/DVPT-style seed module. A recommended form
   is a small down-projection of `E0`, five learned shallow query seeds, soft
   prompt-to-token mixing, and an up-projection back to `D`. This produces
   `I_0` with shape `[B,5,D]` before the first transformer block.
3. At each transformer layer, use `B_l` as the five queries and the paired
   instance prompt set `I_l` as five key/value tokens. The output must remain
   `[B,5,D]`. The default interpretation of "paired" is equal prompt count and
   stable index identity, while allowing the 5x5 attention matrix to let a
   base prompt read all instance prompts. A strict diagonal one-to-one match
   should be a separate ablation, not the default cross-attention.
4. Apply Lite-GRU no-replace to the cross-attention result, producing
   `P_l = B_l + z_l * Delta_l`. Insert `P_l` before MHSA. Keep the prompt
   output after MHSA as `O_l` for propagation; do not confuse `P_l` (generator
   input) with `O_l` (transformer prompt output).
5. For the next layer, propagate `O_l` using the ViaPT rule: project each of
   the five prompt tokens through a train-only PCA basis with `m=128`, then
   concatenate a layer-specific learnable random tail of size `D-m`. Preserve
   the five-token order so that `I_{l+1}` remains `[B,5,D]`. The initial seed
   `I_0` is the shallow image-token output and is not PCA-propagated.

This is a genuine hybrid: the base bank is deep and layer-specific, the first
instance seed is shallow and image-conditioned, and later instance context is
propagated between layers through the ViaPT PCA/tail mechanism. It should be
named as a project hybrid, not as an exact reproduction of DVPT or ViaPT.

For the phrase "mix nearby image tokens", prefer differentiable soft mixing
over hard nearest-token selection. A reasonable initialization choice is to
initialize the five shallow query seeds from five train-only prototypes of the
frozen `E0` token distribution (for example, a small k-means/reservoir
prototype set), then learn the query/key/value projections. If that adds too
much preprocessing, use five truncated-normal learnable queries and record
the seed as a simpler ablation; do not select prototypes using validation or
test tokens.

The main remaining design choices are: base-only versus base-plus-DA-VPT ML,
whether the shallow seed is a pre-block module or an actual first-block
shallow prompt, whether PCA is fit on the post-MHSA prompt output `O_0`, and
whether "paired" means full 5x5 attention or strict diagonal attention. They
must be fixed in the run manifest before implementation.

#### G.2 Semantic warning: do not default to unrestricted 5x5 mixing

The previous G.1 wording that treated full 5x5 cross-attention as the default
is revised. Full 5x5 attention does not numerically add the five base prompts
together, because each base prompt remains a separate query and residual
anchor. However, each query can read a weighted mixture of all five instance
prompts. If DA-VPT has assigned distinct semantic roles to the five base
prompts, this can contaminate the corresponding delta branches and weaken the
meaning of the prompt-to-class mapping.

The safer default is one of the following, in this order:

1. **Paired Lite-GRU conditioning:** keep one `I_m` for each `B_m` and compute
   the reset gate, update gate and candidate from `[B_m, I_m]` only. With one
   instance vector per pair, this is a gated pairwise conditioning block rather
   than meaningful token-level cross-attention, but it preserves semantics.
2. **Block-diagonal cross-attention:** generate `K>1` context slots for each
   instance prompt, giving `[B,5,K,D]`, and let `B_m` attend only to the K
   slots belonging to `I_m`. This retains real cross-attention while keeping
   the five semantic groups separate.
3. **Diagonal-biased 5x5 attention:** allow off-diagonal reads only as a
   declared ablation, with an identity bias or an explicit off-diagonal-mass
   penalty. Log the off-diagonal attention mass and prompt cosine changes.

Therefore, for the main DA-VPT-compatible branch, preserve the index pairing
`B_m -> I_m -> P_m`; do not use unrestricted 5x5 mixing by default. If exactly
five single-vector instance prompts are required, use option 1. If the name
cross-attention must be literal, use option 2 and treat each `I_m` as a small
private context set rather than a single token.

#### G.3 User-approved execution specification — 2026-09-27

The user approved running the no-adapter Generator/Lite-GRU after the
DenseNet MoCo R1 seed-42 pretraining, in a serial queue after 3DINO linear
probe and 3DINO no-adapter DA-VPT `B2_c050`. This resolves the pending choices
for that run:

- Use five trainable base prompts at every native 3DINO block and a shallow
  instance seed generated from patch embeddings `E0` before positional
  embeddings. Seed five query vectors with truncated-normal initialization;
  use learned rank-128 key/value projections and soft prompt-to-token mixing.
- Preserve the index pairing `B_m -> I_m`; use the project Lite-GRU
  no-replace residual update with internal rank `128`.
- After each block's MHSA, pass the five prompt outputs to the next layer by
  train-only PCA with `m=128`, concatenated with learned layer-specific tails.
  Fit PCA from layer-0 post-MHSA prompt outputs on at most 2,048 train prompt
  vectors. Never use validation or test inputs for PCA.
- Keep the native 3DINO backbone frozen, remove both pre/post adapters, and
  use the official task loss only. Do not include DA-VPT metric loss in this
  Generator row.
- Before the scientific Generator run, complete one full training epoch as
  an admission smoke using the train split only; it must not load validation
  or test data. If this smoke fails, do not launch the Generator run.

All three queued rows use the same R1 supervised protocol: seed 42, 30-epoch
scheduler horizon, batch sizes `8/4`, 4 workers and 4 CPU threads, BF16,
`lr=1e-4`, `max_lr=3e-4`, `pct_start=0.2`, patience 10 with early stopping
disabled before epoch 25, and validation-Accuracy checkpoint selection.

## Unchanged result and artifact contract

The 20GB migration changes the execution capacity and concurrency condition;
it does not remove any reporting requirement. Every completed run must keep
the following output contract.

### 1. Run identity and environment

Record before model construction, preferably atomically in
`run_manifest.json`:

- expanded command, working directory, run ID, seed and `concurrency=solo`;
- Git commit or clean-tree assertion plus complete SHA256 inventory of the
  executed Python/shell source and protocol file;
- Python executable/hash, package lock, PyTorch/CUDA/cuDNN/TorchIO/NumPy
  versions, driver/container information and determinism flags;
- GPU UUID/MIG profile, visible VRAM, CPU model/quota, OS/kernel and start/end
  process/GPU occupancy snapshots;
- CSV SHA256, full sorted NPZ inventory `(relative_path, size, SHA256)`, split
  row IDs/class counts and resolved MRI root;
- pretrained checkpoint SHA256, model construction config, trainable parameter
  count and initial trainable-state digest;
- optimizer/scheduler configuration and the validation-only checkpoint rule.

At minimum, the run directory must contain `command.txt`, `meta.json`,
`training_log.txt`, `last.pt`, `best.pt`, `best_acc.pt` and `best_kappa.pt` (or
an explicit reason a model path cannot produce one of them). Never replace
this with a manually copied metric screenshot.

### 2. Training trace and curves

Keep the training history and `training_curves.png` with the same four panels
as the baseline pipeline:

- train/validation loss;
- train/validation Accuracy;
- validation QWK;
- learning rate on the OneCycle schedule.

The textual log must preserve epoch number, train loss/Accuracy, validation
loss/Accuracy/QWK/MAE/off-by-one, best-checkpoint events, early-stop state and
peak VRAM. The curve is an evidence artifact, not an optional visualization.

Compatibility finding: `baselines/common/runner.py` generates
`training_curves.png` automatically, while the current `eviko_conv` trainer
primarily writes the epoch log and specialized diagnostics. A new EViKO/ViaPT
run is not complete for the final table until an equivalent curve artifact and
the underlying history are saved; this is a reporting-completeness requirement,
not permission to alter the training protocol.

### 3. Test metrics, AUC and confusion matrix

The old metric requirements remain exactly in force for every reported
checkpoint:

- Accuracy;
- quadratic weighted kappa (QWK);
- MAE and RMSE;
- off-by-one accuracy;
- macro F1 and per-class precision, recall, F1, support and accuracy;
- macro one-vs-rest ROC-AUC over KL0-KL4 and per-class AUC when defined;
- five-by-five confusion matrix in raw counts and row-normalized form;
- ordered test labels, predictions and class probabilities for every test
  subject;
- reliability/ECE and calibration plot for softmax runs;
- trainable parameter count, checkpoint size and peak allocated/reserved VRAM.

For baseline runs, retain the established artifacts under
`test_evaluation/`, including `test_metrics.json`, per-class CSV, confusion
matrix image and `predictions.npz`. For `eviko_conv`, retain
`test_metrics.json`, `confusion_matrix.png`, `reliability.png` when applicable,
`predictions.csv`, and `dense_W_pre.png`/`dense_W_post.png` for full weighted
DenseBus runs.

Macro AUC must be computed from probabilities from the same checkpoint as the
reported prediction vector. Never combine Accuracy/QWK from `best_acc.pt`
with AUC/confusion/predictions from `best_kappa.pt`. Keep both checkpoint
metric records, but select the paper checkpoint by validation Accuracy (or a
predeclared validation QWK/composite), then test once. The old test-oracle
selection rule is allowed only in rows explicitly labeled exploratory.

### 4. ViaPT and context diagnostics

Every context-generator run additionally keeps:

- `generator_diagnostics.jsonl` with `||B||`, `||delta||`, `||update||`,
  update/base ratio and cosine by layer/prompt/patient;
- Gaussian `mu`, `sigma`, KL and fixed-epsilon policy;
- PCA basis/explained variance/retained dimension and pre/post norms;
- memory source, memory norms/cosines and zero-memory candidate difference;
- cross-attention entropy/diversity, prompt pairwise cosine and gate/rho
  saturation/entropy;
- task versus ML/KL gradient norms routed to base, generator, delta decoder
  and adapter;
- static-versus-dynamic prediction disagreement, confidence/margin,
  calibration, novelty quantiles and per-KL-grade breakdown;
- step time, trainable parameter count and peak VRAM.

No large gate, delta or update norm is by itself evidence that a patient is
special. The diagnostic must show non-collapse, non-identical prompt behavior
and a meaningful relationship to novelty, confidence, calibration or errors.

## References and limitations

- Official values and measured 20GB VRAM: `code/PROTOCOL.md`.
- Current ViaPT invariants and qualification queue:
  `docs/now/FINAL_REPRO_VIAPT_RUN_PLAN_20260904.md`.
- Runtime/reproducibility caveats: `docs/now/REPRODUCIBILITY_AND_DAVPT_BATCH.md`.
- The native 3DINO family is not the same model as ImageNet-inflated ViT-L;
  keep their results in separate comparisons.
- Strict deterministic mode can help diagnose replay drift, but the ordinary
  protocol historically does not guarantee bitwise equality across machines.
  The target is a complete, hash-compatible, validation-selected evidence
  bundle with the execution condition explicitly recorded.

## 2026-09-29 amendment — ViaPT C3 with static B2-style metric loss

The user authorized a no-adapter 3DINO ViaPT run with a DA-VPT B2-style metric
objective as the second job in the post-FFT four-run R1 queue. Its design is
resolved in
[`3DINO_R1_FOUR_RUN_QUEUE_AFTER_MOCO_FT_20260929.md`](3DINO_R1_FOUR_RUN_QUEUE_AFTER_MOCO_FT_20260929.md):
ViaPT C3 uses 5 total prompts, 3 Gaussian image-conditioned prompts, train-only
PCA dimension 128 with at most 2,048 prompt vectors, fixed-sample inference,
and KL beta 0.01. The two remaining static domain prompts serve as metric
proxies with B2 weights beta=lambda=0.05 and mean pooling. Since C3 uses those
static prompts only at block 0, the metric objective is applied at block 0;
the run is named as a ViaPT + ML hybrid, not as pure ViaPT or exact B2.

The 20GB admission includes a one-full-epoch B8 smoke over only the training
split, including the train-only PCA fit and metric-proxy mapping prepass. It
must leave at least 2 GiB by the reserved-memory estimate before the scientific
run starts. The queue and current status live at
`output/migration_20gb_20260917/controllers/3dino_r1_after_fft_four_runs/`.

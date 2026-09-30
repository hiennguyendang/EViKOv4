# DenseNet MoCo va 20GB run order

Decision date: 2026-09-27

This document fixes the execution order for the new 20GB environment. It
combines the current migration queue with the additional DenseNet R1 and MoCo
branch. It does not replace `20GB_PROTOCOL_MIGRATION_DECISION_20260917.md` or
the source-of-truth command/meta/artifact hierarchy.

## 1. Rules before launching

- Use one GPU process at a time: `concurrency=solo`.
- Use fresh output directories for the new environment. Do not resume old
  server artifacts as scientific reruns.
- Check the actual CSV, MRI root, pretrained paths, checkpoint hashes, Python
  executable, GPU/MIG profile and output root before running. If a path or
  checkpoint identity differs, stop and confirm it first.
- Keep the existing reporting contract: validation-selected checkpoint,
  Accuracy, QWK, MAE, RMSE, off-by-one Accuracy, macro/per-class AUC, macro and
  per-class F1, confusion matrix, predictions/probabilities, reliability/ECE,
  training curves, trainable parameter count and peak allocated/reserved VRAM.
- Do not select a final checkpoint from test metrics. Historical test-oracle
  rows remain exploratory only.

The former 2026-09-22 live-table snapshot has been replaced with the current
filesystem audit. The canonical watcher refreshes it every 60 seconds from the queue-specific output paths;
its generated `Run-folder audit` lists the exact folder, metadata pipeline and
artifact state for each declared seed. A metrics file means the test artifacts
exist; command/source/data/checkpoint hashes still need to match before reuse.

On 2026-09-28 the 3DINO R1 linear-probe row was found to point at the stale
folder prefix 3dino_linear_seed42; the completed run is actually
3dino_linear_probe_r1_seed42. The updater now uses the real path and includes
the completed no-adapter DA-VPT run plus the active Generator run.
The watcher PID and log are stored at
`output/migration_20gb_20260917/live_watcher.pid` and
`output/migration_20gb_20260917/live_watcher.log`.

## 1.1 Early stopping for supervised runs

Keep `patience=10` and the 30-epoch OneCycle horizon. Early stop is allowed only
when both conditions hold: at least 25 one-based epochs have completed, and 10
epochs have passed without a new best on the selected validation metric. A new
best resets the stale-epoch counter.

- Best at E9: patience matures at E19, but continue through E25 if no new best.
- Best at E22: reset patience; with a 30-epoch horizon, finish E30 because 10
  stale epochs would not accrue until E32.

This policy is recorded in run metadata as `min_epochs_before_early_stop=25`.
Fixed-horizon SSL pretraining does not use downstream early stopping.

## 2. Exact execution order

### Stage 0 - Environment admission

Run these checks before scientific training:

1. `bash code/check_20gb_startup.sh`.
2. The declared contract tests in the server Python environment.
3. Native 3DINO loader/BF16 B8 smoke when the native 3DINO queue is opened.
4. The exact ViaPT admission smoke immediately before the ViaPT branch.

The current test commands are:

```bash
source code/env_20gb.sh
"$EVK_PYTHON" -m pytest -q code/baselines/common/tests/test_early_stopping.py code/eviko_conv/tests/test_viapt.py code/eviko_conv/tests/test_dense.py code/baselines/densetransformer_3dino/tests/test_davpt_w24.py code/baselines/densenet_MoCo/tests
```

On 2026-09-27 the latest startup gate passed at
`output/startup_checks/20260927T014055Z` with **0 failures**. The server is
Python 3.10.12, PyTorch 2.3.1+cu121 / CUDA 12.1, H100 MIG `2g.20gb` with
19.62 GiB visible VRAM and BF16 enabled. The native 3DINO BF16 B8 smoke peaked
at 7.68 GiB allocated and left 11.94 GiB headroom. CSV, 3DINO checkpoint and
source aggregate hashes matched their pins. This refreshed gate also confirmed
that the results watcher is not a competing trainer. The recorded combined
contract test command passed **35 tests** in 99.34 seconds in the prior
admission check.

The report logged three warnings: this host uses a self-contained venv without
the historical external overlay; its CPU quota was compared against the old
8-CPU expectation; and `nvidia-smi` cannot inspect process details under this
MIG profile. The machine's declared quota is **4 CPU** (`cpu.max=400000
100000`), which is the expected value for this environment; the startup
checker default now reflects that. The exact final ViaPT smoke with its
required `KL beta=0.01` has not been run; run that admission smoke immediately
before opening ViaPT.

Pinned values checked by the gate: CSV SHA256
`b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`, native
3DINO SHA256
`b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`, and
source aggregate SHA256
`a489e915b5399909becfd3ac2f0831faffe87c20cb41d292978c5c0ed72e4fca`.

Do not run R9 on the 20GB machine because it starts two arms and violates the
solo-process policy.

### Stage 1 - DenseNet R1 scratch control

This stage must happen before MoCo pretraining. The existing five-seed
DenseNet result in the live table is the legacy control and is not the R1
control.

Run first:

```text
DenseNet121 scratch + ijepa_r1: seeds 42, 43, 44
```

Execution started on 2026-09-27 at 01:50 UTC. DenseNet R1 scratch seeds 42,
43, 44 and 45 have all passed artifact validation. Seed 45 used the same setup
as the first three: four workers and the 25-epoch early-stop floor. The actual
R1 loader smoke passed with a finite
float32 batch of shape `(1, 1, 120, 160, 160)` and split counts 5,698/815/1,636.
Admission report: `output/startup_checks/20260927T014055Z`. The controller,
per-seed command/provenance, source fingerprint and MRI path/size manifest are
stored under `output/migration_20gb_20260917/`; each next seed starts only
after the previous seed exits successfully and its required artifacts pass
validation.

The live results table declares the five-seed DenseNet series 42/43/44/45/46;
seed 45 is the fourth completed run in that series. On 2026-09-28 the user
approved seed 46, queued to start only after the ordered 3DINO R1 Generator /
Lite-GRU run completes and releases the GPU lock. It uses the same R1 scratch
configuration as seed 45 (physical B8, eval B4, BF16, four workers, patience 10,
and the E25 early-stop floor), with seed 46 and a fresh output folder. Do not
mix legacy-TorchIO and R1 means.

Seed 46 will record a fresh source aggregate. The DenseNet model and shared
data/engine files match seed 45; shared checkpoint/runner and 3DINO/reporting
files have since changed and are listed in the new run provenance.

After seed 46, the user has now requested one DenseNet MoCo v2-style frozen
linear-probe pilot, seed 42. It is queued in
`controllers/run_densenet_moco_linear_probe_after_seed46.py` and will use the
completed R1 MoCo `encoder_q_only.pt`, R1 input pipeline, physical B8, eval B4,
BF16, four workers/four CPU threads, 30 epochs, patience 10 with the E25 floor,
and validation Accuracy checkpoint selection. The encoder and its BatchNorm
stay frozen; only the five-class linear head trains. The queue rechecks the SSL
checkpoint lineage, CSV/MRI manifests, four-CPU quota, CUDA/BF16 and an R1 B8
forward smoke before launch. It takes the shared GPU lock and starts only after
seed 46 and its test artifacts complete. This is a one-seed pilot; partial/full
fine-tuning and any other runs remain unqueued until the user reviews it.

Required per-seed artifacts are `meta.json`, `best_acc.pt`, `best_kappa.pt`,
`last.pt`, `test_evaluation/test_metrics.json`, AUC, confusion matrix,
per-class CSV, predictions and training curves.

### Stage 2 - MoCo memory admission

After seed 45 passed artifact validation, the user approved resuming MoCo. The
search started on 2026-09-27 at 14:22 UTC from B2, increasing by two in fresh
processes. Each trial used the same `ijepa_r1` SSL input path, BF16,
`num_workers=0`, one epoch and two optimizer steps. The guard stopped at B12:
it fit but reserved 18.75 GiB, leaving only 0.87 GiB on the 19.62 GiB MIG
slice. B10 reserved 17.04 GiB, leaving 2.59 GiB, and passed a separate
20-step confirmation with finite loss and valid query/key embeddings. B10 was
selected. The 30-epoch seed-42 R1 MoCo pilot started at 14:28 UTC with four
workers. Search artifacts and selection metadata are under
`output/migration_20gb_20260917/moco/densenet_r1_batch_search/`; the pilot is
under `output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42/`.

A 1 GiB reserve is only about 5% of the slice and is too tight for an
unattended run. As reference, the completed scratch DenseNet R1 B8 run
recorded 10.94 GiB allocated and 14.80 GiB reserved; MoCo adds a second
encoder's parameters, while its no-gradient key path means total activation
memory does not simply double. The first resume attempt stopped before probing
because its provenance guard expected the seed in the wrong metadata field;
the guard was corrected to check both provenance and run metadata, including
seed 45, before the successful search.

```bash
python -m densenet_MoCo.train --stage ssl \
  --csv_path "$EVK_CSV" --data_root "$EVK_DATA_ROOT" \
  --data_pipeline ijepa_r1 --out_dir <fresh-probe-dir> \
  --epochs 1 --max_steps 2 --train_bs <B> --num_workers 0 --amp --seed 42
```

Record allocated/reserved peak VRAM, headroom, finite loss, query/key shape,
queue size/pointer and embedding statistics for every candidate. Select the
largest confirmed physical batch that keeps the 2 GiB reserve. Do not call
gradient accumulation an equivalent contrastive batch.

### Stage 3 - DenseNet MoCo SSL

After Stage 2, run the seed-42 DenseNet121 MoCo v2 pilot with the selected
physical batch and this fixed configuration: 30 epochs, queue `K=4096`,
temperature `0.2`, momentum `0.999`, AdamW with `lr=1e-4` and
`weight_decay=1e-4`, projection dimension `128` and hidden dimension `1024`,
BF16, and four train workers. These are the implementation defaults except for
the worker count, which follows this machine's four-CPU quota. The future
three-seed final SSL baseline may extend the same settings to seeds 42/43/44.

For every SSL run:

1. Train only on the downstream `train` split.
2. Use `data_pipeline=ijepa_r1`.
3. Fix `K`, temperature, momentum, optimizer, epoch horizon and physical batch
   before launching the scientific run.
4. Save `last.pt`, `final.pt`, `encoder_q_only.pt`, `meta.json` and source/data/
   checkpoint hashes.
5. Declare the SSL final epoch before downstream evaluation; do not choose it
   using validation or test labels.

The first MoCo pilot may use seed `42`. For a final SSL baseline, extend to
seeds `42/43/44` and report mean/std with the same protocol for all seeds.

### Stage 4 - MoCo downstream transfer

From each declared `encoder_q_only.pt`, run three separate rows through
`code/baselines/densenet_MoCo/train_transfer.py`:

1. `frozen`: encoder and BatchNorm frozen; train only the five-class head.
2. `partial`: train the head, final DenseNet block and `norm5` by default.
3. `full`: train the complete DenseNet encoder and five-class head.

Use the common runner so all three modes share checkpoint selection, metrics,
artifacts and resume behavior. Keep the legacy
`densenet_MoCo.train --stage downstream` path only for compatibility; do not
use its smaller artifact set as the final benchmark path.

The currently authorized transfer row is the seed-42 `frozen` pilot above.
Do not automatically continue to `partial` or `full` after it completes; inspect
the validation-selected result and live table first.

## 3. Canonical NOW queue after the MoCo branch

The following order follows the user-locked migration order. For a fresh
environment, run every row. For an audit, reuse a row only after command,
source, data, pretrained hash and artifact checks match exactly.

### 3.1 CNN and existing Ours controls

1. ResNet18 full fine-tuning, seed `42`.
2. DenseNet121 scratch + R1, seeds `42/43/44/45/46`.
3. I-JEPA linear probe, seed `42`.
4. I-JEPA + DenseBus Concat, seeds `42/43/44`.
5. I-JEPA + DenseBus Weighted Sum, seeds `42/43/44`.
6. I-JEPA + DenseBus Concat + DA-VPT `B2_c050`, seed `42`.
7. I-JEPA no-adapter + DA-VPT `B2_c050`, seed `42`.
8. 3DINO + DenseBus Weighted Sum, seeds `42/43/44/45/46`.
9. 3DINO + DenseBus Weighted Sum + DA-VPT `B2_c050`, seeds `42/43/44`.

The separate `3DINO + DenseBus Weighted Sum R1` row, if retained as an input
pipeline control, uses seeds `42/43/44` and must not be merged with the regular
weighted-sum row.

### 3.2 Remaining NOW baselines

10. ConvPass with ViT-B ImageNet-21k, seed `42`.
11. ViT-LoRA with ViT-B ImageNet-21k, seed `42`.
12. Old / EViKO-v3, seed `42`.
13. New / DenseTransformer, seeds `42/43/44`.
14. 3DINO linear probe, seed `42`.
15. 3DINO + DenseBus Concat, seed `42`.

This closes the NOW inventory. A row is not complete until every declared seed
has the full artifact set.

## 4. PENDING queue

Open this section only after Stage 0-4 and the complete NOW queue.

### 4.1 Full fine-tuning and PEFT

1. ViT-B full fine-tuning, seed `42`.
2. MobileNetV2, seed `42`.
3. EfficientNet-B0, seed `42`.
4. Raw VPT-Deep control, seed `42`.
5. AdaptFormer, seed `42`.
6. DVPT, seed `42`.
7. EVP, seed `42`.
8. SSF, seed `42`.

### 4.2 Ours pending branches

1. 3DINO + DenseBus Weighted Sum + DA-VPT `E1_ml_last3_c050`, seeds
   `42/43/44`.
2. 3DINO + DenseBus Weighted Sum + DA-VPT `G2_joint_c050`, seeds `42/43/44`.
3. DenseTransformer + DA-VPT using the selected winner, seeds `42/43/44`.
4. ViT-B no-adapter + DA-VPT using the selected winner, seed `42`.
5. 3DINO no-adapter + DA-VPT using the selected winner, seed `42`.
6. I-JEPA + DenseBus Concat + DA-VPT using the selected winner, seeds
   `42/43/44`.
7. 3DINO no-adapter + ViaPT, seed `42`.
8. 3DINO no-adapter + Generator/Lite-GRU, seed `42`.

For every `above winner` row, use the already agreed selector after the
required candidate seeds are complete. Do not mix B2, G2 and E1 artifacts under
one run name.

## 5. ViaPT and Generator admission rules

Do not launch either final no-adapter branch from a generic old launcher.

- ViaPT must use `M=5`, train-only PCA dimension `128`, `KL beta=0.01` and the
  paper-supported fixed-sample inference policy unless averaging is explicitly
  declared.
- The Generator branch is the project hybrid: deep base prompts, shallow
  image-token instance seed, paired Lite-GRU conditioning and ViaPT-style PCA
  propagation. Preserve the five prompt pairings; do not use unrestricted
  cross-prompt mixing as the default.
- Run the exact one-epoch admission smoke for the final implementation before
  any scientific ViaPT/Generator result.

## 6. Explicitly not in this order

Do not automatically execute the old exploratory Phase 1/Phase 2 remainder,
including historical G1/G2/G3/G4 artifacts, self-recency/fixed-mean follow-ups,
or old ViT-L rows. Do not resume incomplete historical generator artifacts.

Also exclude CORAL/CORN abandoned runs, Swin-Tiny/SuPreM OOM runs, invalid
v4-core rows mislabeled as pure 3DINO swaps and R9's concurrent two-arm run.

## 7. Source documents

- `docs/now/20GB_PROTOCOL_MIGRATION_DECISION_20260917.md`
- `docs/now/20GB_MIGRATION_CURRENT_STATUS_20260921.md`
- `docs/now/HUNGPH_LIVE_RESULTS_20GB.md`
- `docs/now/PHASE1_PHASE2_RUN_DESIGN_20260814.md`
- `docs/now/DENSENET_SSL_ARGUMENT_ANALYSIS_20260925.md`

## 8. Filesystem audit snapshot — 2026-09-27

The audit below is based on folder names, `meta.json`, checkpoints, test
metrics, and logs under `output/migration_20gb_20260917/`. “Artifact complete”
means test metrics plus checkpoints are present; it does not certify that the
run's command and hashes match the intended scientific row.

### Existing artifacts

| Folder | State | Interpretation |
|---|---|---|
| `baselines/resnet18_seed42` | Artifact complete | Existing ResNet18 seed 42. |
| `baselines/densenet121_seed42` through `densenet121_seed46` | 5/5 artifact complete | Legacy DenseNet control; these folders are not the new `ijepa_r1` scratch control. |
| `ijepa_r1/ours/ijepa_linear_seed42` | Artifact complete | I-JEPA linear, `data_pipeline=ijepa_r1`. |
| `ijepa_r1/ours/ijepa_densebus_concat_seed42` | Artifact complete | I-JEPA Concat seed 42; seeds 43/44 are absent. |
| `ijepa_r1/ours/ijepa_densebus_weighted_sum_seed42` | Artifact complete | I-JEPA Weighted Sum seed 42; seeds 43/44 are absent. |
| `ijepa_r1/ours/ijepa_densebus_concat_davpt_b2_c050_seed42` | Artifact complete | I-JEPA Concat + DA-VPT B2 seed 42. |
| `ijepa_r1/ours/ijepa_no_adapter_davpt_b2_c050_seed42` | Artifact complete | I-JEPA no-adapter + DA-VPT B2 seed 42. |
| `ijepa_r1/ours/3dino_densebus_concat_seed42` | Artifact complete | 3DINO Concat seed 42, `data_pipeline=ijepa_r1`. |
| `ijepa_r1/ours/3dino_densebus_weighted_sum_seed42` | Artifact complete | Regular 3DINO Weighted Sum seed 42; metadata says `legacy_torchio` despite the parent folder name. |
| `ijepa_r1/ours/3dino_densebus_weighted_sum_r1_seed42` | Artifact complete | Separate 3DINO Weighted Sum R1 control, `data_pipeline=ijepa_r1`. |
| `ijepa_r1/ours/3dino_densebus_winner_davpt_b2_c050_seed42` | Artifact complete | Existing R1 B2 seed 42. Per the 2026-09-30 user instruction, aggregate it with R1 B2 seeds 43/44 in the live table. Keep it separate from the separately declared legacy-pipeline Weighted Sum + DA-VPT B2 row. |
| `ijepa_r1/ours/3dino_densebus_weighted_sum_e1_ml_last3_c050_seed42` | Artifact complete, pending queue | E1 is pending, not part of the current NOW queue. |

### Still pending in the current queue

- DenseNet R1 seed 42 is complete, seed 43 is running and seed 44 is queued;
  seeds 45/46 are not started and remain conditional on the final CNN
  comparator policy.
- I-JEPA Concat and Weighted Sum seeds 43/44.
- 3DINO legacy Weighted Sum seeds 43–46 and optional R1-control seeds 43/44.
- Exact legacy-pipeline `ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_seed{42,43,44}` runs remain pending; the existing `winner_davpt` folder is R1 seed 42 and is grouped with R1 seeds 43/44 for live reporting.
- ConvPass seed 42, ViT-LoRA seed 42, Old/EViKO-v3 seed 42, New/DenseTransformer seeds 42/43/44, 3DINO linear seed 42.

The `output/migration_20gb_20260917/ours/` I-JEPA folders are older duplicates;
specifically, `ours/ijepa_linear_seed42` and
`ours/ijepa_densebus_concat_seed42` have older completed artifacts, while
`ours/ijepa_densebus_weighted_sum_seed42` is only a partial folder; do not count
them in the R1 rows. `W0-S/` has only command/meta/log files and ends in
`KeyboardInterrupt`, so it is incomplete and is not a continuation target in
this run order. The post-R1 MoCo controller is waiting; no batch probes, SSL
pretraining or transfer runs have started yet.

The completed supervised run logs inspected in this audit all reach at least
E25. The two old-patience stops are `baselines/densenet121_seed44` and
`ijepa_r1/ours/3dino_densebus_weighted_sum_seed42`; both stopped at E25. Other
completed logs reach E30. Verify each completed candidate's command and hashes
before reuse.

## 9. User amendment — ordered 3DINO R1 queue after MoCo (2026-09-27)

After the DenseNet MoCo R1 seed-42 SSL run is marked `COMPLETE` in
`moco/densenet_r1_batch_search/workflow_state.tsv` and releases
`GPU_TRAIN.lock`, run these jobs serially in this order. A queue controller has
been started and is waiting for that completion gate:

1. 3DINO R1 linear probe, seed `42`:
   `ijepa_r1/ours/3dino_linear_probe_r1_seed42`.
2. 3DINO R1 no-adapter DA-VPT `B2_c050`, seed `42`:
   `ijepa_r1/ours/3dino_no_adapter_davpt_b2_c050_r1_seed42`.
3. 3DINO R1 no-adapter Generator/Lite-GRU, seed `42`:
   `ijepa_r1/ours/3dino_no_adapter_generator_litegru_r1_seed42`.

Use the shared R1 control settings: 30-epoch OneCycle horizon, physical
train/eval batches `8/4`, 4 data workers and 4 CPU threads, BF16, seed 42,
patience 10 with no early stopping before epoch 25, focal gamma 1.2,
`lr=1e-4`, `max_lr=3e-4`, `pct_start=0.2`, weight decay 0, and validation
Accuracy selection. Keep the native 3DINO checkpoint, R1 CSV and MRI root
recorded with their hashes.

The Generator/Lite-GRU row resolves the pending design choices as follows:
five deep base prompts at every 3DINO block; a shallow seed from initial patch
tokens `E0` with five learned truncated-normal queries and rank 128 soft token
mixing; stable pairwise `B_m -> I_m` Lite-GRU no-replace conditioning; and
train-only PCA (`m=128`, up to 2,048 prompt vectors) fitted to the first
block's post-MHSA prompt output, followed by a learned per-layer tail. Do not
add DA-VPT metric loss to this pure Generator row. Immediately before its
scientific run, require one full train epoch of admission smoke; that smoke
may read only the train split and must not load validation or test data.

The controller and queue state are under
`output/migration_20gb_20260917/controllers/3dino_r1_after_moco_queue/`;
each run keeps its command, provenance, stdout, training log, checkpoints and
test-evaluation bundle in its own output folder. Stop the queue if a stage
fails an artifact or protocol check; later runs must not start after a failed
stage.

## 10. Status update — 2026-09-28

The user stopped the R1 no-adapter Generator/Lite-GRU run manually after 29
complete epochs. Epoch 30 had only begun and is not counted. This was not a
patience-based early stop: the validation-best checkpoint was E28 and the
configured patience had not elapsed. `best_acc.pt` and `best_kappa.pt` both
select E28; each was evaluated separately on the 1,636-subject test split with
the R1 evaluation transform and no augmentation. Both produced Accuracy
61.49%, QWK 0.7454, macro AUC 0.8602, MAE 0.5031, and off-by-one Accuracy
88.63%. Test metrics were not used to select a checkpoint. The live table marks
the row `TESTED; TRAIN STOPPED BY USER AFTER E29`, rather than calling the
training run complete.

The test bundle and evaluation provenance are in
`ijepa_r1/ours/3dino_no_adapter_generator_litegru_r1_seed42/test_evaluation/`;
the Generator run provenance records `user_stopped_tested`, 29 completed
epochs and the incomplete E30. Its training peak VRAM is unavailable because
the user stopped the process before the runner wrote its final peak-memory
record; test-evaluation peaks are recorded separately.

DenseNet121 scratch R1 seed46 was then authorized and started at 2026-09-28
04:26 UTC with four CPU threads/workers, B8, eval B4, BF16, 30-epoch horizon,
patience 10 and the E25 early-stop floor. The first launch exited before E1
because its subprocess lacked the project `PYTHONPATH`; that traceback and
launch provenance are preserved under
`baselines/densenet121_r1_seed46/attempts/launch_01/`. The controller now adds
the same project paths as `code/env_20gb.sh`, and the retry passed the import
gate and entered E1. It remains a single seed46 run; the failed startup
 produced no training checkpoint.

## 11. User-authorized follow-on after MoCo E100 — 2026-09-28

The user has queued one additional seed-42 run to begin only after the DenseNet
MoCo R1 continuation completes at total E100: **3DINO + DenseBus weighted sum +
DA-VPT `G2_joint_c050`**, using the `ijepa_r1` pipeline. This is a one-seed
R1 re-run of G2 settings, separate from the historical G2 sweep and from the
pending B2 row.

The exact setup, admission rule and provenance caveat are in
[`3DINO_DENSEBUS_DAVPT_G2_R1_QUEUE_20260928.md`](3DINO_DENSEBUS_DAVPT_G2_R1_QUEUE_20260928.md).
Its controller waits for the E100 continuation controller's successful
completion, validates the E100 artifact and obtains the shared GPU lock before
running an admission smoke or training. It is not scheduled behind any other
run.

## 12. Interruption recovery and persistent execution — 2026-09-29

The E30→E100 MoCo continuation stopped after its foreground tool session ended.
The last output was 2026-09-28 15:45 UTC in partial total E66 (step 37,528);
the valid `last.pt` is total E65 (step 36,985). The cgroup recorded no OOM
events. Original stdout and step history are archived under
`baselines/densenet_moco_r1_ssl_seed42_continue_to100/attempts/interrupted_20260928_1545Z/`.

The run resumed from the immutable E65 snapshot at 2026-09-29 00:49 UTC, after
the 4-CPU/BF16/RNG-restore admission passed. It retains the original total-E100
horizon and all model/data/optimizer settings; partial E66 rows were removed
from the canonical JSONL so the epoch restarts cleanly. Recovery controller
PID `89021` and trainer PID `89238` were confirmed in a detached server
session. At 05:42 UTC, the user requested a hold on G2 and other follow-on runs
until they reviewed the pretraining. The G2 waiter PID `89599` was stopped
before E100, its output directory was absent, and queue state was recorded as
`USER_HOLD` at that time. The user superseded that hold on 2026-09-29 by
authorizing the four-run queue in §13. The stopped waiter remains stopped; the
new queue has its own post-FFT gate and controller.

At the hold time MoCo was training its final epoch at global step
`56,502/56,900`. The MoCo E100 run continued under the recovery controller.
All future 20GB jobs, queue controllers and watchers must follow the persistent lifecycle rule in
[`20GB_PROTOCOL_MIGRATION_DECISION_20260917.md`](20GB_PROTOCOL_MIGRATION_DECISION_20260917.md).

## 13. User-authorized four-run queue after MoCo fine-tuning — 2026-09-29

After the current partial/full MoCo E100 fine-tuning queue completes, run these
four R1 jobs serially in this exact order: DenseBus weighted sum + DA-VPT G2
seed 42; no-adapter ViaPT C3 + static B2-style ML seed 42; DenseBus weighted
sum + DA-VPT B2 seeds 43 and 44. The G2 row is the previously held row; this
explicit request supersedes its hold. The old G2 waiter is not restarted.

The exact setup, ViaPT/ML interpretation, train-only admission, hashes, output
folders and controller path are in
[`3DINO_R1_FOUR_RUN_QUEUE_AFTER_MOCO_FT_20260929.md`](3DINO_R1_FOUR_RUN_QUEUE_AFTER_MOCO_FT_20260929.md).
The persistent controller is
`output/migration_20gb_20260917/controllers/run_3dino_r1_after_fft_four_runs.py`;
it waits for the full-finetune completion/test gate and obtains the shared GPU
lock before any smoke or scientific run. The live-results updater has
dedicated entries for the new ViaPT hybrid and B2 R1 seeds 43/44.

## 14. User reprioritization — G2 and MoCo full fine-tuning seed 43 — 2026-09-30

The user explicitly stopped the active B2 R1 seed-44 trainer with `SIGINT` at
2026-09-30 00:30:22 UTC. It completed E14 and was interrupted during E15; its
partial checkpoints/logs remain, and it was not test-evaluated. The first three
jobs in §13 completed and passed their artifact checks. The old controller
reported a failed subprocess exit (`rc=-2`) as a result of the requested stop;
`user_requested_stop.json` records the instruction and signal.

The follow-on order is now **G2 R1 seed 43**, then **DenseNet MoCo E100 full
fine-tuning R1 seed 43**. The latter uses the existing E100 MoCo checkpoint
from SSL pretraining seed 42; seed 43 is the downstream fine-tuning seed, not a
new SSL pretraining run. Exact configs and outputs are recorded in
[`G2_AND_MOCO_FFT_SEED43_FOLLOWON_20260930.md`](G2_AND_MOCO_FFT_SEED43_FOLLOWON_20260930.md).

The detached follow-on controller is
`output/migration_20gb_20260917/controllers/run_g2_moco_fft_seed43_after_current_queue.py`.
It accepts the prior queue's failed state only with the recorded user-stop
marker, verifies the three completed run bundles, takes the shared GPU lock,
and runs the two new jobs sequentially. The live-results table now aggregates
G2 R1 seeds 42/43 and tracks MoCo E100 full-fine-tuning seeds 42/43 separately.

### Live status and aggregation — snapshot 2026-09-30 02:37 UTC

- G2 R1 seed 43 is training; E20 has started and E19 is the latest completed
  epoch. It will be aggregated with G2 R1 seed 42 after test evaluation.
- MoCo E100 full-fine-tuning R1 seed 43 is next in the same serial controller
  and has not started. It will be aggregated with the completed matching
  seed-42 fine-tuning run after test evaluation; both use the same E100 SSL
  checkpoint lineage.
- B2 R1 seed 43 is already complete and grouped with the existing R1 seed 42
  run. The old `winner_davpt` folder is the seed-42 member of this group. B2
  seed 44 stopped after E14 without test evaluation, so it is excluded from
  mean ± sample SD.

For these matched R1 seed groups, report mean ± sample SD separately for
`best_acc.pt` and `best_kappa.pt`, using only seeds with test metrics. The live
table and controller state are the current sources for changes after this
timestamp; detailed status is in
[`G2_AND_MOCO_FFT_SEED43_FOLLOWON_20260930.md`](G2_AND_MOCO_FFT_SEED43_FOLLOWON_20260930.md).

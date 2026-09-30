# 3DINO DenseBus + DA-VPT G2 R1 — queued run

Decision date: **2026-09-28**

## Decision

Queue one seed-42 run of **3DINO + full-history DenseBus weighted sum + DA-VPT `G2_joint_c050`** to start immediately after the DenseNet MoCo continuation reaches and validates total E100. Use the current `ijepa_r1` data pipeline and a fresh output directory. This is a one-seed R1 re-run of the G2 settings, not a reuse of the historical G2 artifacts.

The R1 pipeline is explicit because this run joins the active 20GB migration experiments. The older G2 sweep used a different server/runtime. Its parameter selection was informed by historical test Accuracy; therefore this R1 run is an exploratory transfer of that configuration, not an independent preregistered confirmation. Select/retain checkpoints by validation Accuracy. Do not use the new test metrics to retune the setup.

## Exact setup

- Backbone: native 3DINO ViT-L/24 from `/network-volume/pretrained/3dino_vit_weights.pth`.
- Adapter: v3 legacy exact DenseBus, full W24 history (`window=0`), `weighted_sum`, legacy uniform weight initialization, `conv_dim=16`, adapter dropout `0.3`.
- DA-VPT G2: 3 prompts, all 3 guided; `ml_beta=0.05`, `ml_lambda=0.05`, mean pooling, last 3 layers; task gradient reaches prompts; final prompts are included in the head (`last_prompt_to_head=on`, `prompt_head_mode=cls`).
- Training: seed 42, focal loss with gamma 1.2, 30-epoch OneCycle horizon, train/eval batch 8/4, BF16, four workers and four CPU threads, Adam settings `lr=1e-4`, `max_lr=3e-4`, `weight_decay=0`, `pct_start=0.2`, patience 10, early-stop floor E25, selected validation metric Accuracy.
- Fresh output: `output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed42/`.

The exact command is written into the run's `command.txt` immediately before training. The pipeline does not resume or initialize from a previous supervised run.

## Queue and admission

[`run_3dino_densebus_davpt_g2_after_moco100.py`](../../output/migration_20gb_20260917/controllers/run_3dino_densebus_davpt_g2_after_moco100.py) waits for both `moco_ssl=COMPLETE` and `workflow=COMPLETE` from the **E30→E100 continuation controller**, verifies the E100 checkpoint/snapshot and lineage, then takes the shared `GPU_TRAIN.lock`. It checks the pinned CSV and 3DINO checkpoint, four-CPU quota, R1 MRI inventory against the MoCo data manifest, CUDA/BF16/free VRAM, and runs the existing native-3DINO DA-VPT B8 memory smoke before starting G2. That smoke uses a larger prompt/ML shape than G2. It requires at least 2 GiB estimated allocated-memory headroom; if admission fails, it records the failure and does not start training.

No other supervised or test run is scheduled by this controller. The trainer's normal completion path evaluates its validation-selected `best_acc.pt` and `best_kappa.pt` checkpoints on the test split and records the standard artifacts. The test outputs are for reporting only.

## Provenance and result tracking

- Expected CSV SHA256: `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`.
- Expected 3DINO checkpoint SHA256: `b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`.
- Parent sequencing dependency: `baselines/densenet_moco_r1_ssl_seed42_continue_to100/`.
- Controller state and logs: `output/migration_20gb_20260917/controllers/3dino_densebus_davpt_g2_after_moco100/`.
- The live-results updater tracks seed 42 as a separate `G2_joint_c050 R1` row so it is not merged with DA-VPT B2 or the legacy-pipeline G2 sweep.

## Status

The original queue controller started at **12:20 UTC on 2026-09-28** but was attached to a temporary tool session; it did not remain alive after that session ended. At **00:50 UTC on 2026-09-29**, it was relaunched as a detached server process (PID `89599`, PPID 1, its own session) and confirmed `WAITING_FOR_MOCO_E100`.

MoCo itself stopped writing at **15:45 UTC on 2026-09-28**, in a partial total E66. Its last verified checkpoint is total E65, global step 36,985. There were no recorded cgroup OOM events. MoCo has resumed from an immutable E65 recovery snapshot using a detached controller (PID `89021`) and trainer (PID `89238`). The recovery admission confirmed the four-CPU quota, CUDA/BF16, 19.45 GiB free before loading, and successful E65 checkpoint RNG restore. The partial E66 log is archived and its rows have been removed from the canonical training history for a clean replay.

At **05:42 UTC on 2026-09-29**, the user asked to hold G2 and other follow-on runs until reviewing the pretraining. The waiter received SIGTERM and was verified stopped before E100; queue state was recorded as `USER_HOLD` in `user_hold.json`. Its fresh output directory did not exist, so no G2 admission smoke or training began at that time.

At the hold time, MoCo was in its final epoch at global step `56,502/56,900`; the MoCo recovery controller and trainer remain active to finish E100. Queue state and logs are in `output/migration_20gb_20260917/controllers/3dino_densebus_davpt_g2_after_moco100/`.

It will fail closed if E100 is incomplete, a required hash or MRI inventory has changed, another trainer owns the GPU, or the B8 admission smoke does not leave the configured headroom.

## Superseding authorization — 2026-09-29

The user subsequently authorized the G2 seed-42 run as the first entry in a
four-run R1 queue after the current DenseNet MoCo partial/full fine-tuning queue
completes. This authorization supersedes the earlier hold. The stopped
controller above remains historical and is not restarted; the active queue is
documented in
[`3DINO_R1_FOUR_RUN_QUEUE_AFTER_MOCO_FT_20260929.md`](3DINO_R1_FOUR_RUN_QUEUE_AFTER_MOCO_FT_20260929.md)
and is managed by
`output/migration_20gb_20260917/controllers/run_3dino_r1_after_fft_four_runs.py`.

## Execution update — 2026-09-30

The seed-42 run described here completed and was test-evaluated as the first
entry in the four-run queue. It is now the completed seed-42 member of the
G2 R1 aggregate. Its matched seed-43 rerun is currently in progress under the
separate serial follow-on controller; MoCo E100 full fine-tuning R1 seed 43 is
queued after it. See
[`G2_AND_MOCO_FFT_SEED43_FOLLOWON_20260930.md`](G2_AND_MOCO_FFT_SEED43_FOLLOWON_20260930.md)
and the canonical live table for current progress. When seed 43 has its test
bundle, report both G2 seeds as mean ± sample SD per validation-selected
checkpoint.

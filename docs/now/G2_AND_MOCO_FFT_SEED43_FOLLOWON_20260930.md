# G2 and MoCo full-fine-tuning seed 43 follow-on

Decision date: **2026-09-30**

## User reprioritization

The user asked to stop the active 3DINO DA-VPT B2 R1 seed-44 run and start two
new jobs immediately. The seed-44 trainer received `SIGINT` at
**2026-09-30 00:30:22 UTC**. It completed epoch 14 and was interrupted during
epoch 15. Its partial checkpoints and logs are retained; no test evaluation
was run. The four-run controller recorded its generic `FAILED` exit because
the trainer returned `-2`; `user_requested_stop.json` records the explicit
user stop. The first three jobs in that queue completed and passed their
artifact checks.

## New order

After the stopped trainer released the shared GPU lock, run these in order:

1. **3DINO + DenseBus weighted sum + DA-VPT `G2_joint_c050`, R1 seed 43**
   - Output: `output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed43/`
   - Same model/training configuration as completed G2 R1 seed 42, with seed 43.
2. **DenseNet121 MoCo v2 E100 + full fine-tuning, R1 seed 43**
   - Output: `output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed43/`
   - Initialize from `baselines/densenet_moco_r1_ssl_seed42_continue_to100/encoder_q_only.pt` (SHA256 `57fe3764453650e4efa3120841e50ead8965fa8e0c687d699db64b42688a8c7d`).
   - **Seed 43 is the supervised fine-tuning seed.** The SSL checkpoint is the existing seed-42 E100 pretrain; this does not launch a new MoCo pretraining run.

The common R1 settings are physical train/eval batch 8/4, four data workers
and CPU threads, BF16, 30-epoch OneCycle horizon, patience 10 with the E25
early-stop floor, focal gamma 1.2, and validation-Accuracy checkpoint
selection. The MoCo transfer uses `transfer_mode=full`, `lr=1e-4`,
`max_lr=3e-4`, `pct_start=0.2`, and zero weight decay, matching the completed
seed-42 run.

## Server execution

The detached controller
`output/migration_20gb_20260917/controllers/run_g2_moco_fft_seed43_after_current_queue.py`
waits for the previous queue's user-stop record, verifies the completed first
three runs, obtains `GPU_TRAIN.lock`, checks R1 data/checkpoint hashes and the
four-CPU/BF16/GPU admission, then executes the two jobs sequentially. It stops
the chain if a run fails or its final test/provenance bundle is incomplete.

Controller state/logs are under
`output/migration_20gb_20260917/controllers/g2_moco_fft_seed43_after_current_queue/`.
The live-results updater tracks G2 R1 seeds 42/43 together and MoCo E100 full
fine-tuning seeds 42/43 in a separate SSL-transfer row.

Initial execution state: controller PID **116182** started G2 seed 43 at
**2026-09-30 00:36 UTC**. MoCo full fine-tuning seed 43 remains second in the
same queue.

## Reporting rule and status snapshot — 2026-09-30 02:37 UTC

For each identical method/configuration and `ijepa_r1` pipeline, combine a
completed seed 43 with its matching seed 42 in the live table. Report mean ±
sample SD separately for the `best_acc.pt` and `best_kappa.pt` evaluations;
include only seeds that have test metrics. An active run or a user-stopped run
without test evaluation does not enter the aggregate.

| Run | State at snapshot | Aggregation |
|---|---|---|
| G2 R1 seed 42 | Complete and test-evaluated | Pair with G2 R1 seed 43 when seed 43 finishes testing. |
| ViaPT C3 + B2-style ML R1 seed 42 | Complete and test-evaluated | Single-seed result; no other seed is queued. |
| B2 R1 seed 43 | Complete and test-evaluated | Already grouped with the matching seed-42 R1 B2 run; seed 44 is excluded until it has a valid test bundle. |
| B2 R1 seed 44 | User stopped after E14; interrupted during E15; no test evaluation | Partial artifact only; exclude from mean and SD. |
| G2 R1 seed 43 | **Running E20**; E19 is the latest completed epoch | The controller's `current_state.json` says `RUNNING`. After test evaluation, include with G2 R1 seed 42. |
| MoCo E100 full fine-tuning R1 seed 43 | **Queued second**, not started; its output directory does not exist yet | After test evaluation, include with MoCo E100 full-fine-tuning seed 42. Seed 43 is downstream fine-tuning initialized from the existing E100 SSL checkpoint, not a new SSL seed. |

The live table is the canonical metric/status snapshot and refreshes through
`code/watch_migration_live_results.sh`. The queue's current state and execution
history are under
`output/migration_20gb_20260917/controllers/g2_moco_fft_seed43_after_current_queue/`.
The first preflight attempt was rejected because its process scan matched an
inspection shell; no trainer started in that attempt. The controller retried,
passed admission, and started G2 seed 43 at 00:36 UTC.

# DA-VPT B2/F1 follow-on queue — 2026-10-07

## Requested order

After `resnet18_full_ft_seed42` reaches a durable `COMPLETE` state, run these serially before the existing MobileNetV2 MoCo pilot:

1. Native 3DINO weighted-sum DA-VPT `B2_c050`, seeds 44, 45, 46.
2. Native 3DINO weighted-sum DA-VPT `F1_prompt3_c050`, seeds 43, 44, 45, 46.

The controller must finish and release the GPU lock after each stage before starting the next. Every fresh run uses the accepted source snapshot, CSV, MRI root, and native 3DINO checkpoint already recorded by the active queue controller. The physical supervised batches remain 8/4 with BF16 AMP, 30 epochs, Adam `1e-4`, OneCycle max LR `3e-4` with `pct_start=0.2`, zero weight decay, clip 1, focal gamma 1.2, validation Accuracy checkpoint selection, and separate best-Accuracy/best-QWK artifacts.

## Run configurations

| Group | Seeds requested now | Configuration | Existing seed reference |
|---|---|---|---|
| B2_c050 | 44/45/46 | M=5 guided prompts, weighted sum, `v3_legacy_exact`, prompt mixing enabled, mean pool, `ml_last_n=1`, `c=.050` for beta/lambda, task gradient on, prompt-to-head off | Seeds 42 and 43 have test bundles |
| F1_prompt3_c050 | 43/44/45/46 | M=3 guided prompts, otherwise same DA-VPT settings as B2, `c=.050` | Seed 42 has a complete provenance record |

The result watcher is configured to report the mean and sample standard deviation across completed seeds in each matching group. It updates the aggregate as each test bundle appears; partial runs are excluded from the numeric mean until their test metrics exist.

## Artifact handling and provenance

- Historical B2 seed 44 is an unfinished run stopped by SIGINT after epoch 14. It has checkpoints but no test bundle and carries an older source snapshot. The user chose a fresh run in a separate directory; the original folder remains untouched. The new output path is `output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed44_rerun_20261007`.
- B2 seed 42's saved test bundle matches the requested B2 configuration but has no `run_provenance.json`. B2 seed 43 has complete metrics and provenance from source aggregate `287ae99914eb644196e49b75b0faba75bcf42bec7de4b423e9a8c423c34e785a`, older than the active queue snapshot `59f19793c9444f2b5e7ab791dc1e0ef873f855eb687f843af4bf3c31a00fa750`. The live table includes these prior completed seeds as requested and calls out this lineage difference.
- F1 seed 42 is complete under source aggregate `59f19793c9444f2b5e7ab791dc1e0ef873f855eb687f843af4bf3c31a00fa750` and uses the requested M=3, `c=.050` configuration.
- No resume or overwrite is planned for the historical partial B2 seed-44 folder.

## Queue and watcher preparation

The detached controller source under `output/migration_20gb_20260917/controllers/r1_moco_davpt_3dino_20261005/` now contains the seed-parameterized B2/F1 stages and a safe boundary handoff helper. The helper (PID `69440`) stopped safely at the ResNet full-fine-tuning boundary when its `nvidia-smi` process query returned `[Insufficient Permissions]`; it did not launch a trainer. An independent audit confirmed source aggregate `59f19793c9444f2b5e7ab791dc1e0ef873f855eb687f843af4bf3c31a00fa750`, ResNet full-fine-tuning provenance `COMPLETE`, no trainer-like process or GPU device-fd user, and a free `GPU_TRAIN.lock`. The detached controller was restarted as PID `78776` at `2026-10-07T13:34:08Z`; its startup gate passed and it is verifying prior artifacts before B2 seed44. The live results watcher PID `61541` is alive and declares B2 seeds 42–46 and F1 seeds 42–46, with the fresh B2 seed-44 folder override.

## Live execution status

At `2026-10-07T13:35:43Z`, the restarted controller launched B2 seed 44 at `output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed44_rerun_20261007` (trainer PID `79320`, controller PID `78776`). Its preflight is `PASS`, run provenance is `RUNNING`, and it uses accepted source aggregate `59f19793c9444f2b5e7ab791dc1e0ef873f855eb687f843af4bf3c31a00fa750`. The shared GPU lock is held by the queue and the trainer log has begun recording. B2 seeds 45/46 and F1 seeds 43–46 are pending and will run serially after successful completion of the prior stage. ResNet18 full fine-tuning is `COMPLETE`; its artifacts were skipped as valid during controller replay.

The watcher remains alive as PID `61541`; it will refresh the aggregate result table every 60 seconds. The B2 aggregate currently includes its two completed historical seeds; the running seed44 enters the mean after its test bundle is written.

## Requested continuations: existing F1 and B2 seed45 through E30

The user also requested resuming the existing F1 seed45 run. After F1 seed46 finishes, continue in this order: F1 seed45, then B2 seed45. Both original folders have valid E25 `last.pt` checkpoints with model, optimizer, scheduler, and RNG state. No new seed45 run directories are created.

F1 seed45's original provenance is `COMPLETE` at E25, with configuration M=3, `c=.050`, `ml_last_n=1`, task gradient on, and `last_prompt_to_head=off`. Its `last.pt` SHA256 is `3a94370845c0785f21892ea909c0fe7196b9ae2d5b0befadc50cc8d493780178`; its source manifest matches the accepted queue snapshot, and all 11 original required artifacts match their recorded hashes. Its sidecar preflight is `READY_TO_RESUME_AFTER_F1_46`.

Both continuations use `--resume --epochs 30 --patience 31`, retaining the saved optimizer/scheduler/RNG and original OneCycle horizon. Since the trainer rejects `patience=0`, effective patience 31 prevents stopping before E30. Before each in-place continuation, the entire original E25 folder is copied to a separate controller archive and verified. The old test bundle is preserved in that archive, removed from the canonical folder during training, and regenerated only after the resumed run completes; the results watcher keeps the same seed45 rows and recomputes the group mean ± sample SD.

F1 seed45 audit: `controllers/r1_moco_davpt_3dino_20261005/f1_seed45_resume_preflight.json`.

The user clarified that no new seed45 run is wanted: continue the original `3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed45` output from its saved E25 checkpoint through E30, after F1 seeds 43–46 finish. The original run is `COMPLETE` at E25 after early stopping (`patience=10`, stale count 11). Its source manifest matches the accepted snapshot `59f19793c9444f2b5e7ab791dc1e0ef873f855eb687f843af4bf3c31a00fa750`, and all 11 artifacts declared in its completed provenance match their saved hashes.

The existing `last.pt` has SHA256 `9b796c9198c4a439faf80e45f857cd25d6bb59cafb31ae4c8fb06afac805ca22`, records zero-based epoch 24 (25 completed epochs), and contains model, optimizer, scheduler, and RNG states. The saved OneCycle scheduler is at step 17825 of 21390, so resuming keeps the original 30-epoch schedule. `engine.train()` supports `--resume` and starts from `checkpoint_epoch + 1`. The queue will use `--resume --epochs 30 --patience 31`; 31 is above the stale count and fixed horizon, so the remaining five epochs run without early stopping. The original directory remains the canonical seed45 row; a full snapshot is archived before the test bundle and training outputs are refreshed in place.

At the latest live audit, F1 seed46 was running under trainer PID `99150`, with controller PID `78776`. Boundary helper PID `96598` waits for that run to finish and pauses before MobileNetV2; continuation helper PID `97910` then restarts the controller from the updated queue source. Results watcher PID `61541` is alive. The controller will resume F1 seed45 and then B2 seed45 in their canonical folders, archiving each E25 state and refreshing each result row after E30 evaluation completes.

# Four 3DINO R1 runs after DenseNet MoCo fine-tuning

Decision date: **2026-09-29**

## Queue request and execution rule

The user authorized these four runs in this exact order, after the current
DenseNet MoCo E100 partial/full fine-tuning queue completes:

1. 3DINO + DenseBus weighted sum + DA-VPT `G2_joint_c050`, R1, seed 42.
2. 3DINO no-adapter + ViaPT C3 with B2-style metric loss, R1, seed 42.
3. 3DINO + DenseBus weighted sum + DA-VPT `B2_c050`, R1, seed 43.
4. 3DINO + DenseBus weighted sum + DA-VPT `B2_c050`, R1, seed 44.

The detached controller at
`output/migration_20gb_20260917/controllers/3dino_r1_after_fft_four_runs/`
waits for the partial/full fine-tuning controller to mark both stages complete
and verifies the full fine-tune's test bundle and provenance. It then obtains
the shared `GPU_TRAIN.lock` and runs every admission smoke and training process
serially. A failed admission or run stops the queue before the next model.

The R1 supervised protocol is fixed across the four runs: train/eval batches
8/4, four data workers and four CPU threads, BF16, 30-epoch OneCycle horizon,
patience 10 with no early stopping before E25, focal gamma 1.2, Adam
`lr=1e-4`, `max_lr=3e-4`, `pct_start=0.2`, weight decay 0, and validation
Accuracy checkpoint selection. The queue verifies the R1 CSV SHA256
`b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`, the
native 3DINO checkpoint SHA256
`b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`,
the four-CPU quota, CUDA/BF16 availability, and idle GPU memory before work.

## Model settings

| Order | Output folder | Fixed model factors |
|---|---|---|
| 1 | `ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed42` | Full W24 legacy DenseBus weighted sum, DA-VPT G2: 3 prompts/3 guided, beta=lambda=0.05, mean pooling, last 3 layers, task gradients on, final prompts included in the head. |
| 2 | `ijepa_r1/ours/3dino_no_adapter_viapt_c3_ml_b2_c050_r1_seed42` | No adapters, ViaPT C3, 5 total prompts: 3 image-conditioned instance prompts plus 2 static domain prompts; train-only PCA m=128 over at most 2,048 prompt vectors; fixed-sample inference; KL beta=0.01. The Proxy-Anchor weights are 0.05/0.05 with mean pooling. Metric loss runs at block 0, where the two static domain proxies enter attention. |
| 3 | `ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed43` | Full W24 legacy DenseBus weighted sum, DA-VPT B2: 5 prompts/5 guided, beta=lambda=0.05, mean pooling, last layer, task gradients on, prompt head off. |
| 4 | `ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed44` | Same B2 factors as seed 43. |

### ViaPT plus metric-loss interpretation

This is a named project hybrid, not a faithful ViaPT-only result or an exact
DA-VPT B2 reproduction. ViaPT C3 replaces the three instance slots with
image-conditioned Gaussian prompts at block 0 and propagates prompt outputs
using train-only PCA. Its remaining two static domain prompts are the class
proxies. Because C3 does not reinsert those static prompts at later blocks,
the B2-style metric objective uses them at block 0 only. Two proxies cover the
five KL grades through the existing contiguous class-to-proxy mapping. The run
records this as `viapt_ml_layer_policy=first_block_static_domain_proxies`.

The controller requires a one-full-epoch B8 admission smoke for this new
combination. It fits PCA and initializes the metric mapping from training
examples, then trains one complete epoch using only the training split; it
must not load validation or test data. At least 2 GiB of reserved-memory
headroom is required before the scientific run starts.

## Run tracking

- Initial queue state (2026-09-29 11:54 UTC): detached controller PID **105572** is
  `WAITING_FOR_FFT`; the full-fine-tune seed-42 trainer is still active. No
  requested 3DINO run or admission smoke has started.
- Queue state, controller log, source manifest, input manifest and admission
  reports are under
  `output/migration_20gb_20260917/controllers/3dino_r1_after_fft_four_runs/`.
- The ViaPT train-only admission artifacts are under
  `ijepa_r1/ours/admission_smokes/3dino_no_adapter_viapt_c3_ml_b2_c050_r1_seed42/`.
- Each scientific run records its command, source/data/pretrained hashes,
  training logs, checkpoints, validation-selected test bundle, and provenance
  in its own output folder.
- The live-results updater has separate rows for the R1 B2 follow-up seeds and
  for ViaPT C3 + B2-style ML; neither is merged with legacy-pipeline B2 runs.

The prior G2 `USER_HOLD` was recorded before this authorization. This four-run
queue supersedes that hold for the G2 seed-42 row and still respects its
original sequencing dependency: G2 cannot start until the current fine-tuning
queue is complete.

### 2026-09-30 user reprioritization

The user stopped B2 seed 44 during epoch 15 after epochs 1–14 completed. Its
partial checkpoints and log are retained and it was not evaluated on test. The
three earlier queue entries completed. The replacement order is G2 seed 43,
then MoCo E100 full fine-tuning seed 43; see
[`G2_AND_MOCO_FFT_SEED43_FOLLOWON_20260930.md`](G2_AND_MOCO_FFT_SEED43_FOLLOWON_20260930.md).

At the **2026-09-30 02:37 UTC** status snapshot:

| Queue item | Status | Result handling |
|---|---|---|
| G2 R1 seed 42 | Complete; test bundle present | Pair with G2 R1 seed 43 after its test run. |
| ViaPT C3 + B2-style ML R1 seed 42 | Complete; test bundle present | One-seed result. |
| B2 R1 seed 43 | Complete; test bundle present | Live table aggregates it with the matching R1 seed 42. |
| B2 R1 seed 44 | User-stopped after E14, interrupted in E15; not test-evaluated | Keep artifacts for audit; exclude from aggregation. |
| Follow-on G2 R1 seed 43 | Running; E20 in progress at snapshot | Next, MoCo full fine-tuning seed 43 runs after G2 finishes. |
| Follow-on MoCo E100 full fine-tuning R1 seed 43 | Queued; not started | Aggregate with matching seed 42 after test evaluation. |

For both follow-on seed-43 runs, the live-results table will compute mean ±
sample SD with the corresponding seed-42 run, separately for each validation-
selected checkpoint. Only completed test-evaluated seeds count; B2 seed 44 is
not currently eligible. See the linked follow-on note for controller state and
the exact output paths.

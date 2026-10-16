# Post-PEFT R1 research queue

Updated 2026-10-12 UTC. The upstream native 3DINO PEFT queue (PID `215879`)
passed its completion marker and 35-run artifact audit. ResNet18 MoCo SSL
pretraining completed at 2026-10-11 04:37 UTC; the post-PEFT queue reuses its
recorded encoder checkpoint.

The active post-PEFT queue now has **40 runs**, capped at **3 concurrent
trainers** with NW6/EW3 per trainer. All ImageNet ViT-L runs and their preflight
were removed from this queue. Four 3DINO DenseBus concat + DA-VPT B2 runs
(seeds 43–46) initially replaced those slots; seed 42 has now been added for a
five-seed group. Four 3DINO AdaptFormer + DA-VPT B2 runs (seeds 43–46) extend
the existing seed-42 hybrid.

## Requested queue

| Stage | Runs | Seeds | Output prefix |
|---|---:|---|---|
| ResNet18 MoCo v2 pretraining, 100 epochs | 1 | 42 | `resnet_moco/resnet18_moco_ssl_seed42` |
| ResNet18 MoCo linear probe | 1 | 42 | `resnet_moco/resnet18_moco_linear_seed42` |
| ResNet18 MoCo partial fine-tuning (layer4 + head) | 1 | 42 | `resnet_moco/resnet18_moco_partial_ft_seed42` |
| ResNet18 MoCo full fine-tuning | 5 | 42–46 | `resnet_moco/resnet18_moco_full_ft_seed*` |
| Native 3DINO ConvPass + DA-VPT B2 hybrid | 5 | 42–46 | `native_3dino/3dino_convpass_davpt_b2_r1_seed*` |
| Native 3DINO LoRA + DA-VPT B2 hybrid | 1 | 42 | `native_3dino/3dino_lora_davpt_b2_r1_seed42` |
| Native 3DINO AdaptFormer + DA-VPT B2 hybrid | 5 | 42–46 | `native_3dino/3dino_adaptformer_davpt_b2_r1_seed*` |
| Native 3DINO SSF + DA-VPT B2 hybrid | 1 | 42 | `native_3dino/3dino_ssf_davpt_b2_r1_seed42` |
| Native 3DINO no-adapter + DA-VPT B2 | 5 | 42–46 | `native_3dino/3dino_no_adapter_davpt_b2_r1_seed*` |
| Native 3DINO DenseBus weighted sum | 5 | 42–46 | `native_3dino/3dino_densebus_weighted_sum_r1_seed*` |
| Native 3DINO DenseBus concat | 5 | 42–46 | `native_3dino/3dino_densebus_concat_r1_seed*` |
| Native 3DINO DenseBus concat + DA-VPT B2 | 5 | 42–46 | `native_3dino/3dino_densebus_concat_davpt_b2_r1_seed*` |
| **Total** | **39** |  | `output/server_80gb_20261008/post_peft_queue/` |

The new concat + DA-VPT B2 group uses the native 3DINO v3-legacy adapters,
`dense_mix=concat`, full 24-layer DenseBus, five learned prompts/proxies,
`beta=lambda=.05`, mean-pool metric guidance on the last block, task gradients
to prompts, and a CLS head. It uses the R1 input pipeline and the standard
queue recipe: train batch 8, eval batch 4, BF16, 30 epochs, early stopping by
validation Accuracy, patience 10 and minimum 25 epochs.

## Execution and resume

Controller: `code/run_post_peft_research_queue_47.sh` (the filename is retained;
the controller's task total is now 40). The current 35-run controller is allowed
to finish first; a chained continuation reruns its completion checks, preserves
completed outputs, and then launches the new DenseBus seed-42 run and four
AdaptFormer seeds. Snapshot:
`output/server_80gb_20261008/queue_control/post_peft_r1_20261010/source_snapshots/run_post_peft_research_queue_40_no_vitl_plus_adaptformer_20261012.sh`.
Continuation launcher:
`output/server_80gb_20261008/queue_control/post_peft_r1_20261010/continue_with_adaptformer_after_35.sh`.

The queue resumes supervised runs from their atomic `last.pt`, restoring model,
optimizer, scheduler, training state and captured RNG, and appends to the
existing console log. If an interrupted attempt has no resumable checkpoint,
the controller moves the entire attempt directory under
`queue_control/post_peft_r1_20261010/interrupted_runs/` before creating a fresh
attempt. On 2026-10-12, concat baseline seeds 43 and 44 resumed from E13 and E8;
the incomplete seed-45 attempt without `last.pt` was preserved in that archive
and restarted. Three trainers are active under NW6/EW3; live status is in
`controller_state.json` and the latest controller log in the same
`queue_control/post_peft_r1_20261010/` directory.

Each new task records its command, R1 manifest with data/source/pretrained
hashes, logs, validation-selected checkpoints and separate test artifacts. The
live-results block in `docs/now/HUNGPH_LIVE_RESULTS_20GB.md` is refreshed as
queue tasks complete. Existing completed run directories are preserved and
skipped on resume.

## Follow-up: selected DenseBus mix + DVPT

On 2026-10-12, the five-seed DenseBus concat + DA-VPT B2 mean test Accuracy
(67.24%) exceeded the documented historical weighted-sum mean (67.16%) by
0.08 percentage points. This test-driven mix choice is exploratory. A separate
DenseBus + DVPT series uses the selected mix, R1 recipe, 50 prompts, latent
dimension 20 and a CLS head. Seed 42 is running; seeds 43 and 44 are queued
sequentially after it, using NW6/EW3 and one trainer at a time.

The continuation controller is
`output/server_80gb_20261008/queue_control/post_peft_r1_20261010/continue_densebus_dvpt_seeds43_44_20261012.py`.
It writes a run manifest and preflight record for each seed and refreshes the
live result table after each completed test evaluation. The result-table target
seed list is 42, 43 and 44.

## Native 3DINO and MoCo notes

- The native 3DINO ConvPass + DA-VPT B2 group uses five prompts/proxies,
  `beta=lambda=.05`, mean-pool metric guidance on the last block, task gradient
  to prompts, a CLS head and native ConvPass residuals before and after each
  block. LoRA, AdaptFormer and SSF seed-42 hybrids apply feature-space PEFT
  branches alongside DA-VPT's raw deep prompts. VPT and DVPT are not combined
  with DA-VPT B2 in this queue because they add another prompt-token mechanism.
- Five no-adapter native 3DINO DA-VPT B2 runs use seeds 42–46, five raw
  prompts/proxies and metric guidance on the last block; the adapter is disabled
  while DA-VPT remains enabled.
- Native 3DINO DenseBus concat and weighted-sum controls use v3-legacy adapters
  and `window=24`; `window=0` is reserved for full-depth sentinel behavior in
  the no-adapter prompt group.

## MoCo SSL resource accounting — 2026-10-11

The completed 80GB queue pretrain is ResNet18 MoCo SSL, despite living under
the densenet_MoCo code package. Its recorded parameter counts are 33,816,512
trainable query-branch parameters and 67,633,024 total query-plus-EMA-key
parameters. The training metadata reports 6.13 GiB peak allocated and 7.47 GiB
peak reserved. The live-results tables display allocated peak VRAM; metadata
continues to retain both allocated and reserved values. The updater also shows
both parameter counts, and train.py records them for future MoCo SSL runs.

The older DenseNet121 MoCo E100 run is documented under
output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/,
but that historical output tree is not mounted in this workspace. The current
20GB live-results rows show peak memory for downstream linear-probe/partial/
full-transfer runs, not the DenseNet SSL pretraining run. Its B10 memory
admission result (17.04 GiB reserved) is a short probe and must not be reported
as the full-training peak. DenseNet121 MoCo parameter counts from the current
model definition are 12,423,424 trainable query-branch parameters and
24,846,848 total query-plus-EMA-key parameters; the old run's measured peak
still needs its original meta.json or training log.


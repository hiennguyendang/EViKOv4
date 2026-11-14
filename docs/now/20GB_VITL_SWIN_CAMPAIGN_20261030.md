# 20GB ViT-L/Swin Campaign — R1 Run Design

Status: implementation and server handoff prepared on 2026-10-30.

## Execution update — 2026-11-02

The initial 19-run queue is revised as follows:

- Do not run the six SuPreM Swin variants. The Swin preflight loaded only 126
  of the encoder's 182 tensors, so the backbone did not meet the complete-load
  requirement.
- Let the already-running non-Swin campaign finish its admitted ViT-L runs.
- Then run seeds 43–46 for both native 3DINO DenseBus + DA-VPT A1 variants:
  `concat` and `weighted_sum`. Seed 42 is already complete for each variant.
- Keep the existing batch-8 R1 settings. Report each A1 variant separately as
  mean ± sample SD across completed seeds, including seed 42.

The revised result table contains 21 run entries: five no-DenseBus B2 seeds,
five A1 seeds for each DenseBus mix, and six ViT-L runs. The detached A1
continuation waits for the current campaign lock before it launches, and the
live results watcher records both groups as their test artifacts appear.

This document is the run manifest for the next 20GB server campaign. It does
not replace the source code or the actual run artifacts. For a completed run,
the command, `meta.json`, logs, checkpoint provenance and test artifacts are
the final evidence.

## 1. Scientific scope

The campaign adds three comparisons to the current EViKO/3DINO evidence:

1. native 3DINO ViT-L/24 with the existing pre/channel and post/spatial
   adapters but without DenseBus history;
2. the existing DenseBus + DA-VPT A1 control, with metric guidance disabled;
3. the same EViKO design transferred to ImageNet-21k ViT-L/16 and the
   supervised SuPreM Swin encoder.

The ViT-L and Swin groups use the same six design slots: DenseBus concat,
DenseBus weighted-sum, each with DA-VPT B2, and each with the project
stage/token vanilla-DVPT variant. The backbone is changed between groups; the
adapter/prompt comparison is kept as aligned as the architectures allow.

This campaign is parameter-efficient. The large pretrained backbone is frozen
unless a future run explicitly declares otherwise. Every run has a five-class
KL head and uses validation Accuracy to select the checkpoint before test.

## 2. Fixed R1 protocol

All 19 runs use the following settings:

| Item | Fixed value |
|---|---|
| data pipeline | `ijepa_r1` (the current R1 input contract) |
| task mode | `ordinal` = five KL classes, not an ordinal loss |
| physical train batch | **8** |
| evaluation/test batch | 4 |
| train/eval workers | 4 / 2 on the current 20GB server |
| gradient accumulation | none |
| precision | BF16 AMP |
| epochs / patience | 30 / 10 |
| early-stop floor | epoch 25 |
| optimizer | Adam, `lr=1e-4`, weight decay 0 |
| scheduler | OneCycleLR, max LR `3e-4`, `pct_start=.2`, `div_factor=10`, `final_div_factor=1000` |
| gradient clip | 1 |
| task loss | focal, gamma `1.2` |
| selection | validation Accuracy; test only after selection |
| default seed | 42 unless the run table says otherwise |

The launcher must never lower batch 8 automatically. If a model fails the
20GB memory admission, the run is marked `BLOCKED_ADMISSION` and stops. The
operator may later decide whether to change the protocol; the queue does not
make that scientific decision silently.

The retained artifacts are the existing R1 set: Accuracy, QWK, MAE, RMSE,
off-by-one Accuracy, macro/per-class AUC, macro/per-class F1, confusion
matrix, probability/prediction files, training curves, trainable parameter
count, peak allocated/reserved VRAM, source/data/checkpoint hashes and the
validation-selected checkpoint provenance.

## 3. Exact run queue

### Group 1 — native 3DINO, no DenseBus, DA-VPT B2 — 5 runs

| Run name | Seed | Backbone/adapters | DenseBus | Prompt configuration |
|---|---:|---|---|---|
| `3dino_no_densebus_davpt_b2_r1_seed42` | 42 | native 3DINO ViT-L/24; existing v3-legacy pre/channel + post/spatial adapters | disabled | 5 raw deep prompts, 5 guided prompts, ML `beta=.05`, `lambda=.05`, last layer |
| `3dino_no_densebus_davpt_b2_r1_seed43` | 43 | same | disabled | same |
| `3dino_no_densebus_davpt_b2_r1_seed44` | 44 | same | disabled | same |
| `3dino_no_densebus_davpt_b2_r1_seed45` | 45 | same | disabled | same |
| `3dino_no_densebus_davpt_b2_r1_seed46` | 46 | same | disabled | same |

`dense_mix=none` is an explicit new state. It does not remove either
adapter, change adapter dropout, or change the v3 adapter bottleneck. It only
sets the adapter history window to zero internally, so no earlier bus is
concatenated or mixed. The public native-3DINO `window=0` sentinel remains
reserved for full detected W24 history; this distinction prevents an
accidental change to the old native semantics.

### Group 2 — native 3DINO, DenseBus + DA-VPT A1 — 2 runs

| Run name | Seed | DenseBus | Prompt configuration |
|---|---:|---|---|
| `3dino_densebus_concat_davpt_a1_r1_seed42` | 42 | concat | raw five prompts, CLS-only head, ML off |
| `3dino_densebus_weighted_sum_davpt_a1_r1_seed42` | 42 | learned weighted sum | raw five prompts, CLS-only head, ML off |

A1 is intentionally not B2: it keeps the prompt path but disables the
metric-guidance loss. It is a DenseBus control, not evidence for DA-VPT's ML
effect.

### Group 3 — ImageNet-21k ViT-L/16 inflated to 3D — 6 runs

The checkpoint must be a bare ImageNet-21k ViT-L/16 state dict with the source
shape contract `dim=1024`, `depth=24`, `heads=16`, `mlp_dim=4096`, and
`dim_head=64`. The existing loader performs center-weighted 2D-to-3D patch
inflation with spatial patch size 16 and frame patch size 12. Do not substitute
ViT-B/16, ViT-L/32, a classifier-only checkpoint, or a checkpoint whose key
layout has not passed the loader audit.

| Run name | DenseBus | Prompt |
|---|---|---|
| `vitl_densebus_concat_r1_seed42` | concat | none |
| `vitl_densebus_weighted_sum_r1_seed42` | weighted sum | none |
| `vitl_densebus_concat_davpt_b2_r1_seed42` | concat | five DA-VPT prompts, ML B2 |
| `vitl_densebus_weighted_sum_davpt_b2_r1_seed42` | weighted sum | five DA-VPT prompts, ML B2 |
| `vitl_densebus_concat_dvpt_vanilla_r1_seed42` | concat | 50-prompt vanilla DVPT, bottleneck 20 |
| `vitl_densebus_weighted_sum_dvpt_vanilla_r1_seed42` | weighted sum | 50-prompt vanilla DVPT, bottleneck 20 |

The generic DenseTransformer path now uses SDPA attention for this group. The
DVPT implementation keeps 50 prompt tokens in the sequence, performs the
shared low-rank prompt-to-token update after attention, and carries the prompt
state through the block MLP. It is the repository's vanilla-DVPT control, not
a claim of exact equivalence to every paper implementation.

### Group 4 — SuPreM Swin encoder, stage-level EViKO — 6 runs

The checkpoint is `supervised_suprem_swinunetr_2100.pth`. The decoder is not
used. The encoder has four stages with input/output channel widths
`48→96→192→384→768` and `(2,2,2,2)` block depths, matching the checkpoint's
`swinViT` encoder. The stage-level classifier reuses the Swin encoder
implementation from `code/baselines/swin/src/model.py`; the SwinUNETR decoder
is not instantiated. Preflight must confirm every frozen encoder parameter is
loaded before the batch-8 memory admission.

| Run name | DenseBus | Prompt |
|---|---|---|
| `swin_stage_densebus_concat_r1_seed42` | stage-level concat | none |
| `swin_stage_densebus_weighted_sum_r1_seed42` | stage-level weighted sum | none |
| `swin_stage_densebus_concat_davpt_b2_r1_seed42` | stage-level concat | five stage-level DA-VPT prompts, ML B2 |
| `swin_stage_densebus_weighted_sum_davpt_b2_r1_seed42` | stage-level weighted sum | five stage-level DA-VPT prompts, ML B2 |
| `swin_stage_densebus_concat_dvpt_vanilla_r1_seed42` | stage-level concat | 50 stage-level vanilla-DVPT prompts |
| `swin_stage_densebus_weighted_sum_dvpt_vanilla_r1_seed42` | stage-level weighted sum | 50 stage-level vanilla-DVPT prompts |

The new `denseswin2/src/stage_model.py` is deliberately separate from the
old per-block `denseswin2` implementation. At each of the four stage
boundaries it does: pre adapter → frozen Swin stage → post adapter → optional
prompt residual. DenseBus histories are stage histories, with shape-checked
interpolation when a later stage has lower spatial resolution. This is a
project-defined stage-level analogue, not an exact window-token DA-VPT or
DVPT reproduction.

## 4. Admission risks

The existing migration evidence already recorded that ImageNet-inflated ViT-L
at physical batch 8 exceeded a 20GB slice, and the historical Swin path also
had an OOM. These runs are still queued because the requested question is
important, but they must be admitted honestly:

- the static preflight checks paths, hashes, CUDA and CPU quota;
- the first actual model run is the model-specific BF16 admission;
- a memory failure creates `BLOCKED_ADMISSION` and leaves batch 8 unchanged;
- a non-memory failure creates `FAILED` and requires source/log inspection;
- no concurrent trainer is allowed on this 20GB campaign.

## 5. Code entrypoints

- native 3DINO: `code/baselines/densetransformer_3dino/train.py`
- ImageNet ViT-L: `code/baselines/densetransformer/train.py`
- stage-level Swin: `code/baselines/denseswin2/stage_train.py`
- stage-level Swin model: `code/baselines/denseswin2/src/stage_model.py`
- static admission: `code/preflight_20gb_vitl_swin_campaign.sh`
- serial queue: `code/run_20gb_vitl_swin_campaign.sh`

The generated run tree is expected under
`output/20gb_vitl_swin_20261030/`, grouped as `native_3dino/`, `vitl/`
and `swin/`.

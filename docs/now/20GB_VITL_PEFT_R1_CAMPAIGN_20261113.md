# 20GB R1 Campaign — 3DINO DenseBus Controls and ViT-L PEFT

Date: 2026-11-13  
Status: run design and code prepared; server data/checkpoint paths and GPU admission have not been checked from this local workspace.

## Scope and final count

The existing automated campaign contains **21 runs**. Add five standalone
PAdapter runs after that queue, bringing the planned total to **26 runs**. The
initial list described five 3DINO no-DenseBus runs and five DenseBus-mean runs.
The later clarification split DenseBus mean into two arms, with and without
DA-VPT B2. Therefore the automated queue has 15 native 3DINO runs followed by
six ViT-L runs.

| Group | Configuration | Seeds | Runs |
|---|---|---:|---:|
| 1 | Native 3DINO, no DenseBus, no DA-VPT | 42–46 | 5 |
| 2a | Native 3DINO, DenseBus mean, no DA-VPT | 42–46 | 5 |
| 2b | Native 3DINO, DenseBus mean + DA-VPT B2 | 42–46 | 5 |
| 3 | ImageNet-21k ViT-L/16 PEFT and hybrids | 42 | 6 |
| 4 | Native 3DINO + PAdapter | 42–46 | 5 |
| **Planned total** |  |  | **26** |

All runs use R1. The existing launcher runs Groups 1–3 serially; run Group 4
manually and serially as runs 22–26 after the launcher completes.

## Fixed R1 protocol

The active 20GB migration protocol is the more specific authority for this
campaign; its worker counts supersede the historical 8/4 values in
`code/PROTOCOL.md`.

| Setting | Value |
|---|---|
| Input pipeline | `ijepa_r1` |
| Train / evaluation batch | **8 / 4 physical samples** |
| Gradient accumulation | 1; none |
| Train / evaluation workers | 4 / 2 |
| Precision | BF16 AMP |
| Task | Five KL grades, `--mode ordinal` |
| Epochs / patience | 30 / 10; early-stop floor 25 |
| Optimizer | Adam, `lr=1e-4`, weight decay 0 |
| Scheduler | OneCycleLR, max LR `3e-4`, `pct_start=.2`, `div_factor=10`, `final_div_factor=1000`, cosine |
| Gradient clip | 1 |
| Task loss | Focal, gamma 1.2 |
| Checkpoint selection | Validation Accuracy (`best_acc.pt`); test once after selection |
| Process policy | One GPU training process at a time |

R1 training preprocessing is foreground z-score using the 20th percentile,
clipped to `[-5, 5]`, one isotropic random crop scale in `[0.5, 1.0]` resized
trilinearly to `(120,160,160)`, then a random flip on axis `-3` with probability
0.5. Validation and test use foreground z-score only. The implementation of
record is `code/baselines/ijepa/data.py`; every command must pass
`--data_pipeline ijepa_r1`.

Do not lower batch 8 or change worker counts automatically. If the actual 20GB
server has fewer than four CPUs in its cgroup, or if any model fails admission,
record the condition and ask before changing the protocol.

## Group 1 — native 3DINO, no DenseBus, no DA-VPT

Run names:

| Seed | Run directory name |
|---:|---|
| 42 | `3dino_no_densebus_r1_seed42` |
| 43 | `3dino_no_densebus_r1_seed43` |
| 44 | `3dino_no_densebus_r1_seed44` |
| 45 | `3dino_no_densebus_r1_seed45` |
| 46 | `3dino_no_densebus_r1_seed46` |

Keep native 3DINO ViT-L/24 and both current v3-legacy adapters: pre/channel and
post/spatial. Set `dense_mix=none`, which removes the earlier bus history while
retaining the two adapters. Use no prompt path and the regular CLS classifier.
This group is distinct from the already recorded no-DenseBus + DA-VPT B2
results.

## Group 2a — native 3DINO, DenseBus mean, no DA-VPT

Run names:

| Seed | Run directory name |
|---:|---|
| 42 | `3dino_densebus_mean_r1_seed42` |
| 43 | `3dino_densebus_mean_r1_seed43` |
| 44 | `3dino_densebus_mean_r1_seed44` |
| 45 | `3dino_densebus_mean_r1_seed45` |
| 46 | `3dino_densebus_mean_r1_seed46` |

Retain both v3-legacy adapters. At each layer, `dense_mix=mean` takes the
arithmetic mean of the earlier buses in that adapter's history. The run uses
full-history W24. It introduces no learned DenseBus mixing weights and no
prompts.

## Group 2b — native 3DINO, DenseBus mean + DA-VPT B2

Run names:

| Seed | Run directory name |
|---:|---|
| 42 | `3dino_densebus_mean_davpt_b2_r1_seed42` |
| 43 | `3dino_densebus_mean_davpt_b2_r1_seed43` |
| 44 | `3dino_densebus_mean_davpt_b2_r1_seed44` |
| 45 | `3dino_densebus_mean_davpt_b2_r1_seed45` |
| 46 | `3dino_densebus_mean_davpt_b2_r1_seed46` |

Keep the same v3-legacy adapters and arithmetic DenseBus mean as Group 2a. B2
means five raw deep prompts, five guided prompts, Proxy-Anchor guidance on the
last layer only, `beta=lambda=0.05`, mean-pooled patch features, task gradients
to prompts enabled, and a CLS-only classification head. The native 3DINO CLI
expresses selected final-layer guidance as `ml_last_n=1`. There is no prompt
concatenation into the classifier head.

## Group 3 — ImageNet-21k ViT-L/16 PEFT — six runs

Use the generic ImageNet ViT-L path, not the native 3DINO checkpoint. The
expected source architecture is `dim=1024`, `depth=24`, `heads=16`,
`mlp_dim=4096`, and `dim_head=64`. Inflate the ViT-L/16 patch projection to the
3D input using the existing center-weighted Gaussian rule, sum RGB channels,
and use the existing 3D-interpolated original positional embedding. Input
patch grid is `10 x 10 x 10` plus CLS.

For every ViT-L row, freeze the pretrained ViT backbone and disable EViKO v3
pre/channel and post/spatial adapters and DenseBus (`identity` pre/post and
`window=0`). The selected PEFT method, DA-VPT prompts when named, and five-way
head are trainable.

| Order | Run name | PEFT branch | Prompt path |
|---:|---|---|---|
| 1 | `vitl_adaptformer_r1_seed42` | Adaptformer, bottleneck 64 | None |
| 2 | `vitl_convpass_r1_seed42` | Convpass, bottleneck 16, 3D conv kernel 3 | None |
| 3 | `vitl_dvpt_vanilla_r1_seed42` | None | Existing vanilla DVPT: 50 prompts, latent dimension 20 |
| 4 | `vitl_davpt_b2_r1_seed42` | None | DA-VPT B2 |
| 5 | `vitl_adaptformer_davpt_b2_r1_seed42` | Adaptformer, bottleneck 64 | DA-VPT B2, jointly trained |
| 6 | `vitl_convpass_davpt_b2_r1_seed42` | Convpass, bottleneck 16, 3D conv kernel 3 | DA-VPT B2, jointly trained |

The generic ViT-L Adaptformer and Convpass implementations are ports of the
existing native 3DINO PEFT branches. Adaptformer adds its normalized bottleneck
residual after attention. Convpass adds its 3D convolutional bypass around the
attention and MLP residuals. The Convpass grid must match all 1,000 patch
tokens; the CLS token follows the current implementation's separate singleton
path through the same convolution.

All DA-VPT rows use the B2 values above. The generic ViT-L trainer selects its
final guided layer with `ml_layers=last1`. Hybrid rows train the named PEFT
branch together with DA-VPT, prompts and classifier. Vanilla DVPT is not given
DA-VPT metric guidance.

## Group 4 — native 3DINO + PAdapter — five standalone runs

Run `3dino_padapter_r1_seed42` through
`3dino_padapter_r1_seed46` sequentially, after the existing 21-run launcher
has finished. They use the native 3DINO ViT-L/24 checkpoint and the shared R1
protocol. The backbone is frozen; the PAdapter modules and five-class CLS head
are trainable. These runs do not use EViKO's pre/channel or post/spatial CNN
adapters, DenseBus, or DA-VPT.

| Seed | Run directory name |
|---:|---|
| 42 | `3dino_padapter_r1_seed42` |
| 43 | `3dino_padapter_r1_seed43` |
| 44 | `3dino_padapter_r1_seed44` |
| 45 | `3dino_padapter_r1_seed45` |
| 46 | `3dino_padapter_r1_seed46` |

The vendored PAdapter module is pinned to upstream revision
`e0084f4a9d86fca11e41bfc76bd1c64f5991bddd`. Retain the upstream image defaults:
`cat_mode=x_p`, `learn_mode=add`, `local=p_a_m`, bottleneck 32, and scalar
setting `0.` (the upstream implementation makes this a learnable scalar
initialized to one). One module is applied per Transformer block before
MHSA. For native 3DINO it operates on 1001 tokens (CLS plus 1000 volume patches)
at width 1024; it does not append tokens to the attention sequence. The model
has 3,158,557 trainable parameters, including the classification head.

The local validation-only smoke **passed** with batch 2 on an RTX 4060 Laptop
GPU. It loaded two validation MRI volumes, loaded all 342 reported 3DINO
checkpoint keys with no missing or unexpected keys, and returned finite logits
of shape `[2,5]` and normalized class probabilities. It did not train, calculate
validation metrics, or load training/test MRI volumes. The local checkpoint SHA256 was
`b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`.
This batch-2 laptop smoke does not establish batch-8 admission on the server.

Before training on the server, verify the data/checkpoint paths and checkpoint
identity as described in the handoff, then run the synthetic batch-8 BF16
admission check. Do not lower the shared batch size if admission fails; stop
and report the failure for a protocol decision.

```bash
PYTHONPATH="${EVK_PROTOCOL_SITE:+$EVK_PROTOCOL_SITE:}$EVK_ROOT/code/baselines:$EVK_ROOT/code" \
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  "$EVK_PYTHON" "$EVK_ROOT/code/baselines/padapter/preflight_r1.py" \
  --pretrained_path "$EVK_DINO" --batch 8
```

After admission passes and the other campaign process has exited, run the
training loop below. It starts one seed at a time and stops if any run fails.
The shared PAdapter trainer sets
`validation_selected_only=True` internally, selects `best_acc.pt` by
validation Accuracy, and evaluates the selected checkpoint on test once. Do
not add the `--validation_selected_only` CLI flag; this trainer does not define
that flag.

```bash
export PYTHONPATH="${EVK_PROTOCOL_SITE:+$EVK_PROTOCOL_SITE:}$EVK_ROOT/code/baselines:$EVK_ROOT/code"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
set -e
for seed in 42 43 44 45 46; do
  out="$EVK_OUT_ROOT/native_3dino/3dino_padapter_r1_seed${seed}"
  if [[ -e "$out" ]]; then
    echo "STOP: inspect existing PAdapter output before retrying: $out" >&2
    exit 2
  fi
  "$EVK_PYTHON" "$EVK_ROOT/code/baselines/padapter/train.py" \
    --csv_path "$EVK_CSV" --data_root "$EVK_DATA_ROOT" \
    --pretrained_path "$EVK_DINO" \
    --out_dir "$out" \
    --data_pipeline ijepa_r1 --mode ordinal --seed "$seed" \
    --train_bs 8 --eval_bs 4 --num_workers 4 --grad_accum_steps 1 \
    --epochs 30 --patience 10 --min_epochs_before_early_stop 25 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --weight_decay 0 \
    --focal_gamma 1.2 --grad_clip 1 --early_stop_metric accuracy \
    --loss focal --padapter_bottleneck 32 --padapter_dropout 0 --amp
done
```

These standalone runs are not included in
`code/run_20gb_vitl_peft_r1_20261113.sh` or the existing campaign updater. Keep
it serial with the other GPU work and preserve its complete output bundle for
manual result-table entry after it finishes.

## Exact queue and code entrypoints

The executable serial queue is `code/run_20gb_vitl_peft_r1_20261113.sh`.
It writes to:

```text
output/20gb_vitl_peft_r1_20261113/
  native_3dino/<run_name>/
  vitl/<run_name>/
  vitl_preflight/manifest.json
```

Relevant implementation paths:

- native 3DINO trainer/model: `code/baselines/densetransformer_3dino/train.py`, `src/model.py`, `src/native_peft.py`;
- PAdapter extension: `code/baselines/padapter/train.py`, `src/model.py`, `preflight_r1.py`, and `UPSTREAM.md`;
- ImageNet ViT-L trainer/model: `code/baselines/densetransformer/train.py`, `src/model.py`;
- ViT-L PEFT admission: `code/baselines/densetransformer/preflight_vitl_peft_r1.py`;
- shared data/training/evaluation: `code/baselines/common/config.py`, `data.py`, `engine.py`, `runner.py`;
- R1 data transform: `code/baselines/ijepa/data.py`;
- static server preflight: `code/preflight_20gb_vitl_peft_r1.sh`;
- live table updater: `code/update_20gb_vitl_peft_r1_results.py`;
- canonical table preservation and shared file lock: `code/update_migration_live_results.py`.

## Result and artifact requirements

Select only `best_acc.pt` using validation Accuracy, then test that selected
checkpoint once. Do not use test Accuracy or QWK to choose between checkpoints.
The results table records Accuracy, QWK, macro AUC, macro F1, MAE, RMSE,
off-by-one Accuracy, trainable parameter count, peak allocated VRAM, and full
artifact status. Five-seed groups report mean and sample SD.

A full result bundle includes:

- `best_acc.pt`, `training_curves.png`, `meta.json`, `command.txt`, logs and run manifest;
- `test_evaluation/test_metrics.json`, with class-wise metrics and AUC;
- `test_evaluation/predictions.npz` with predictions, labels and probabilities;
- the confusion-matrix image and per-class CSV (including per-class AUC where defined).

The updater owns only a marked section in `docs/now/HUNGPH_LIVE_RESULTS_20GB.md`.
It uses a file lock shared with the existing 20GB updater before replacing the
section. Do not manually rewrite the other live-result sections.

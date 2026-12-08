# 3DINO self-recency DenseBus follow-up (R1)

Date: 2026-12-05  
Status: run design reviewed; the no-DenseBus reference is reported complete by
the user; both self-recency arms are pending. No training or data/checkpoint
validation was run from this local workspace.

## Purpose and exact comparison

This note records one completed reference and two new self-recency arms:

| Role | Configuration | Seeds | Status |
|---|---|---:|---|
| Reference | Native 3DINO + both v3-legacy adapters, no DenseBus, no prompts | 42–46 | Complete, as reported by the user |
| Self-recency arm A | Native 3DINO + both v3-legacy adapters + weighted-sum DenseBus, 0.70 current / 0.30 history init, no prompts | 42–46 | Pending |
| Self-recency arm B | Same as arm A, 0.99 current / 0.01 history init, no prompts | 42–46 | Pending |

The two new arms add **10 pending runs** in total: five seeds per initialization.

The reference keeps the pre/channel and post/spatial adapters. “No DenseBus” means
the adapters receive no history bus; it does not remove the adapters. Both arms
use the same R1 data/training protocol, seeds, backbone and adapter design.

The current local live-results document records the reference seed 42, but does
not yet show seeds 43–46 for this exact no-prompt configuration. The user reports
that all five seeds are complete. When those server artifacts are available in
this workspace, reconcile the live table from their metadata and test artifacts
before citing multi-seed metrics. The older local reproduction note
[`LOCAL_3DINO_NO_DENSEBUS_R1_20261107.md`](LOCAL_3DINO_NO_DENSEBUS_R1_20261107.md)
describes separate batch-4/accumulation pilots; those are not substitutes for
the server's R1 batch-8 results.

### Interpretation boundary

Comparing arm A with arm B tests the effect of changing the self/history
initialization mass while keeping the DenseBus architecture and other settings
fixed. Comparing either self-recency arm with the no-DenseBus reference tests a
broader configuration change: it adds DenseBus as well as its initialization,
so that comparison does not isolate initialization alone.

## Self-recency arm A: history mass 0.30

Run five independent seeds: `42, 43, 44, 45, 46`.

| Component | Setting |
|---|---|
| Backbone | Native 3DINO ViT-L/24, frozen |
| Adapters | Existing v3-legacy pre/channel and post/spatial adapters |
| DenseBus | `weighted_sum`, full causal history W24 |
| Initialization | `self_recency_softmax` |
| Local/current mass at initialization | `0.70` |
| Total history mass at initialization | `0.30` |
| History decay | `0.80` per age step, normalized over available history |
| Pre/post mixing | Separate pre and post learned logits |
| Prompt path | None: no DA-VPT, DVPT, or instance prompts |
| Dense scalar schedule | `none`; do not use `explore_commit` |
| Classifier | Existing five-class CLS head |

At layer \(l>0\), the model reduces the current local adapter feature and prior
buses to the adapter bottleneck, then combines the current feature with causal
history:

\[
z_l = \alpha_{l,\mathrm{self}}r_l + \sum_{j<l}\alpha_{l,j}a_j,
\qquad
\alpha_l=\operatorname{softmax}([s_l,W_{l,0},\ldots,W_{l,l-1}]).
\]

The initial logits make `alpha_self = 0.70` and the total history probability
`0.30`. The 0.30 history mass is distributed geometrically by decay 0.80, so the
most recent history bus receives the largest share. Pre and post adapters have
their own mixing parameters. This is an initialization prior: all mixing logits
remain trainable and can move away from 70/30 during training.

## Self-recency arm B: history mass 0.01

Run five additional independent seeds: `42, 43, 44, 45, 46`. Keep every setting
from arm A fixed and change only `--dense_history_init_mass` from `0.3` to
`0.01`.

| Component | Setting |
|---|---|
| Initialization | `self_recency_softmax` |
| Local/current mass at initialization | `0.99` |
| Total history mass at initialization | `0.01` |
| History decay | `0.80` per age step, normalized over available history |
| Other model, data, optimization and R1 settings | Identical to arm A |

The history remains nonzero, so the history logits retain a gradient path from
the start of training. This is a near-identity prior: it strongly favors the
current local adapter feature while allowing the model to learn to use earlier
buses. It is not mathematically identical to `current=1.00/history=0.00`.

With `dense_scalar_schedule=none`, the self and history logits are ordinary
trainable model parameters and use the regular Adam/OneCycle learning-rate
schedule. Do not apply a special scalar learning-rate multiplier or schedule.
`--window 0` means the detected full backbone history (W24) in this native
3DINO implementation; it does not disable DenseBus. DenseBus is disabled only
by `--dense_mix none`.

## R1 protocol

Use the active 20GB R1 values from
[`20GB_VITL_PEFT_R1_CAMPAIGN_20261113.md`](20GB_VITL_PEFT_R1_CAMPAIGN_20261113.md):

| Setting | Value |
|---|---|
| Data pipeline | `ijepa_r1` |
| Task | Five KL grades, `--mode ordinal` |
| Physical train/evaluation batch | `8 / 4` |
| Gradient accumulation | `1` (none) |
| Train workers | `4` (the shared runner uses half for evaluation) |
| Precision | BF16 AMP |
| Epochs / patience | `30 / 10`; early-stop floor `25` |
| Optimizer | Adam, `lr=1e-4`, weight decay `0` |
| Scheduler | OneCycleLR, max LR `3e-4`, `pct_start=0.2`, `div_factor=10`, `final_div_factor=1000`, cosine |
| Task loss | Focal, gamma `1.2` |
| Gradient clip | `1` |
| Selection | Best validation Accuracy; evaluate test after selection |
| Process policy | One GPU training process at a time; run seeds serially |

Keep the R1 augmentation, preprocessing, split, checkpoint-selection rule and
all batch/worker settings unchanged. Do not resume another run or reuse its
output directory. Resolve the data and pretrained paths on the server before
launching. The validated CSV SHA256 is
`b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`; the
expected native 3DINO checkpoint is `3dino_vit_weights.pth` with SHA256
`b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c`.

## Code audit

The existing native 3DINO entrypoint supports this configuration; no code
change is required:

- [`train.py`](../../code/baselines/densetransformer_3dino/train.py) exposes
  `--dense_mix`, `--dense_weight_init`, `--dense_history_init_mass`,
  `--dense_history_decay`, `--dense_scalar_schedule`, `--prompt_mode` and the
  common R1 arguments.
- [`model.py`](../../code/baselines/densetransformer_3dino/src/model.py)
  implements separate pre/post self-recency logits and the causal history
  mixture. `dense_mix=none` bypasses history while retaining both adapters;
  `weighted_sum` enables the history mixer.
- [`runner.py`](../../code/baselines/common/runner.py) includes the trainable
  model parameters in Adam, uses the shared OneCycleLR schedule, writes
  `dense_weight_scalars.json`, selects the validation checkpoint, and writes
  evaluation artifacts.

The CLI defaults are **not** the requested experiments: `dense_mix` defaults to
`concat`, `dense_weight_init` to `legacy_uniform`, and history mass to `0.2`.
Pass all requested flags explicitly, especially `--dense_mix weighted_sum`,
`--dense_weight_init self_recency_softmax`, and
`--dense_history_init_mass 0.3` for arm A or `0.01` for arm B.
`--dense_scalar_schedule none` and `--prompt_mode none` are also explicit in
the commands below to make each run manifest unambiguous. Both history-mass
values are accepted by the current code; no implementation change is needed.

## Server command template

Set these variables to the resolved paths on the server after checking them:

```bash
export EVK_PY=/path/to/eviko/.venv/bin/python
export EVK_CSV=/path/to/data/unified_xray_mri_label.csv
export EVK_MRI=/path/to/data/SAG_3D_DESS_v2_full/MRI_Numpy
export EVK_DINO=/path/to/pretrained/3dino_vit_weights.pth
export EVK_OUT=/path/to/output/3dino_densebus_self_recency_r1
```

Run arm A's five seeds serially, then arm B's five seeds serially. This keeps
one GPU training process active at a time:

```bash
set -euo pipefail
for seed in 42 43 44 45 46; do
  run_name="3dino_densebus_weighted_sum_self_recency_h030_r1_seed${seed}"
  out_dir="${EVK_OUT}/${run_name}"
  mkdir -p "$out_dir"
  "$EVK_PY" -u code/baselines/densetransformer_3dino/train.py \
    --csv_path "$EVK_CSV" \
    --data_root "$EVK_MRI" \
    --pretrained_path "$EVK_DINO" \
    --out_dir "$out_dir" \
    --data_pipeline ijepa_r1 --mode ordinal --seed "$seed" \
    --train_bs 8 --eval_bs 4 --num_workers 4 --grad_accum_steps 1 \
    --epochs 30 --patience 10 --min_epochs_before_early_stop 25 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --weight_decay 0 \
    --loss focal --focal_gamma 1.2 --grad_clip 1 \
    --early_stop_metric accuracy --amp --validation_selected_only \
    --window 0 --adapter_mode v3_legacy_exact \
    --conv_dim 16 --dropout_adapter 0.3 \
    --dense_mix weighted_sum \
    --dense_weight_init self_recency_softmax \
    --dense_history_init_mass 0.3 --dense_history_decay 0.8 \
    --dense_scalar_schedule none --dense_scalar_lr_mult 1.0 \
    --prompt_mode none --model_variant adapter
done

for seed in 42 43 44 45 46; do
  run_name="3dino_densebus_weighted_sum_self_recency_h001_r1_seed${seed}"
  out_dir="${EVK_OUT}/${run_name}"
  mkdir -p "$out_dir"
  "$EVK_PY" -u code/baselines/densetransformer_3dino/train.py \
    --csv_path "$EVK_CSV" \
    --data_root "$EVK_MRI" \
    --pretrained_path "$EVK_DINO" \
    --out_dir "$out_dir" \
    --data_pipeline ijepa_r1 --mode ordinal --seed "$seed" \
    --train_bs 8 --eval_bs 4 --num_workers 4 --grad_accum_steps 1 \
    --epochs 30 --patience 10 --min_epochs_before_early_stop 25 \
    --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --weight_decay 0 \
    --loss focal --focal_gamma 1.2 --grad_clip 1 \
    --early_stop_metric accuracy --amp --validation_selected_only \
    --window 0 --adapter_mode v3_legacy_exact \
    --conv_dim 16 --dropout_adapter 0.3 \
    --dense_mix weighted_sum \
    --dense_weight_init self_recency_softmax \
    --dense_history_init_mass 0.01 --dense_history_decay 0.8 \
    --dense_scalar_schedule none --dense_scalar_lr_mult 1.0 \
    --prompt_mode none --model_variant adapter
done
```

The paths above are placeholders. Before running, confirm that the command
resolves to the intended CSV, MRI root and pretrained checkpoint and that the
output root is fresh. Do not start these jobs from the local laptop; this is a
server run plan.

## Required result review

For every seed, retain the exact command and metadata, source/data/pretrained
hashes, training log and curve, validation-selected checkpoint provenance,
`dense_weight_scalars.json`, test metrics, predictions and confusion matrix.
Check that metadata records R1, seed, `weighted_sum`,
`self_recency_softmax`, the correct history mass (`0.3` for arm A, `0.01` for
arm B), decay `0.8`, full W24, no prompt, batch `8/4`, workers `4`, and BF16
AMP. Report each arm separately across all five seeds; do not pool the two
initializations as one configuration.

Report each seed and the mean ± sample SD across all five seeds for test
Accuracy, QWK, macro AUC and the requested class-level metrics. Check the
confusion matrix and training curves for every run. The test set is for final
reporting after validation-based checkpoint selection; do not use test metrics
to choose checkpoints or tune a follow-up configuration. Update
[`HUNGPH_LIVE_RESULTS_20GB.md`](HUNGPH_LIVE_RESULTS_20GB.md) only after the
server artifacts have been reviewed.

## Related source documents

- [`20GB_VITL_PEFT_R1_CAMPAIGN_20261113.md`](20GB_VITL_PEFT_R1_CAMPAIGN_20261113.md) — current 20GB R1 protocol.
- [`3DINO_DENSETRANSFORMER_DAVPT_TECHNICAL_SPEC_20261012.md`](3DINO_DENSETRANSFORMER_DAVPT_TECHNICAL_SPEC_20261012.md) — DenseBus and model terminology.
- [`PHASE1_PHASE2_RUN_DESIGN_20260814.md`](PHASE1_PHASE2_RUN_DESIGN_20260814.md) — historical self-recency experiments; its old 0.20-history prior and `explore_commit` arm are not either new initialization arm.
- [`LOCAL_3DINO_NO_DENSEBUS_R1_20261107.md`](LOCAL_3DINO_NO_DENSEBUS_R1_20261107.md) — local no-DenseBus reproduction and pilots; not evidence for the reported server five-seed baseline.

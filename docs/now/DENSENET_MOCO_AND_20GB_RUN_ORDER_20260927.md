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

The live table in `docs/now/HUNGPH_LIVE_RESULTS_20GB.md` is dated 2026-09-22.
It is a snapshot, not proof that the later queue is complete. Refresh it from
the actual output artifacts before deciding whether a row is done.

## 2. Exact execution order

### Stage 0 - Environment admission

Run these checks before scientific training:

1. `bash code/check_20gb_startup.sh`.
2. The declared contract tests in the server Python environment.
3. Native 3DINO loader/BF16 B8 smoke when the native 3DINO queue is opened.
4. The exact ViaPT admission smoke immediately before the ViaPT branch.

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

Use a new output root. After this initial three-seed control, add seeds `45/46`
if the final CNN comparator keeps the declared five-seed policy. Do not mix
legacy-TorchIO and R1 means.

Required per-seed artifacts are `meta.json`, `best_acc.pt`, `best_kappa.pt`,
`last.pt`, `test_evaluation/test_metrics.json`, AUC, confusion matrix,
per-class CSV, predictions and training curves.

### Stage 2 - MoCo memory admission

Run this smoke on the actual 20GB server with the declared SSL pipeline:

```bash
for B in 4 8 12; do
  bash code/baselines/densenet_MoCo/scripts/train.sh \
    /network-volume/evk/output/moco_mem_smoke_b${B} \
    --data_pipeline ijepa_r1 \
    --epochs 1 --max_steps 2 --train_bs "$B" --num_workers 0 --amp
done
```

If B12 still has safe headroom, B16 may be tested. Record allocated/reserved
peak VRAM, finite loss, query/key shape, queue size/pointer and embedding
statistics. Select one largest safe physical batch and keep it fixed for every
MoCo seed. Do not call gradient accumulation an equivalent contrastive batch.

### Stage 3 - DenseNet MoCo SSL

After Stage 2, run DenseNet121 MoCo v2-style pretraining:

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

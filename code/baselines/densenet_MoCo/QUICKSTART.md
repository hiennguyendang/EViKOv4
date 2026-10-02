# 3D CNN + MoCo v2 Quick Start

Run these commands on the server from the repository checkout. The folder
`densenet_MoCo` must remain beside `densenet` and `common` under `baselines/`.

## 1. Environment

```bash
cd /network-volume/<project>/code/baselines
source /network-volume/<project>/code/env_20gb.sh
python -c "import torch, torchio, numpy, pandas; print(torch.__version__); print(torchio.__version__)"
```

Set the data and output paths:

```bash
export EVK_CSV=/network-volume/<data>/unified_xray_mri_label.csv
export EVK_DATA_ROOT=/network-volume/<data>/SAG_3D_DESS_v2_full/MRI_Numpy
export EVK_OUT=/network-volume/<project>/output/baselines/densenet_MoCo
```

The unified CSV must contain `mri_path`, `kl_grade` and `subset`. The loader
automatically uses `subset == train` for SSL and `train/val/test` downstream.

For separate CSV files, use instead:

```bash
export EVK_TRAIN_CSV=/network-volume/<data>/SAG_3D_DESS_v2_full/train.csv
export EVK_VAL_CSV=/network-volume/<data>/SAG_3D_DESS_v2_full/validation.csv
export EVK_TEST_CSV=/network-volume/<data>/SAG_3D_DESS_v2_full/test.csv
```

## 2. Tests

```bash
python -m pytest -q densenet_MoCo/tests
```

## 3. SSL pretraining

```bash
bash densenet_MoCo/scripts/train.sh "$EVK_OUT/ssl_seed42"
```

The legacy default is DenseNet121. The same launcher now accepts the shared
backbone registry:

```bash
bash densenet_MoCo/scripts/train.sh "$EVK_OUT/resnet18_ssl_seed42" \
  --backbone resnet18

bash densenet_MoCo/scripts/train.sh "$EVK_OUT/mobilenetv2_ssl_seed42" \
  --backbone mobilenetv2

bash densenet_MoCo/scripts/train.sh "$EVK_OUT/efficientnet_b0_ssl_seed42" \
  --backbone efficientnet-b0
```

EfficientNet support is implemented for future runs; it is not part of the
current immediate R1 queue.

For the post-control R1 SSL run, add `--data_pipeline ijepa_r1`. The default
remains `legacy_torchio` so historical MoCo commands keep their old behavior.

The launcher uses the protocol defaults: batch 8, evaluation batch 4,
workers 8, seed 42 and BF16 AMP. Preflight runs before training.

Expected important outputs:

```text
$EVK_OUT/ssl_seed42/final.pt
$EVK_OUT/ssl_seed42/last.pt
$EVK_OUT/ssl_seed42/encoder_q_only.pt
$EVK_OUT/ssl_seed42/meta.json
```

To resume an interrupted SSL run, keep the same output directory and horizon:

```bash
bash densenet_MoCo/scripts/train.sh "$EVK_OUT/ssl_seed42" --resume
```

The SSL checkpoint restores both encoders, projectors, queue, queue pointer,
optimizer and saved RNG state. Worker-level augmentation state is not promised
to be bit-exact across a restart.

## 4. Downstream transfer

```bash
MOC_STAGE=downstream bash densenet_MoCo/scripts/train.sh \
  "$EVK_OUT/downstream_seed42" \
  --ssl_checkpoint "$EVK_OUT/ssl_seed42/encoder_q_only.pt"
```

This loads only `encoder_q`, freezes the DenseNet encoder and BatchNorm
statistics, and trains a new feature-dimension-specific five-class head.
Validation selects the
downstream `best.pt`; SSL checkpoints are selected by the declared final epoch.

For the common benchmark runner, which also supports partial/full transfer and
the complete metric/artifact contract:

```bash
bash densenet_MoCo/scripts/transfer.sh "$EVK_OUT/transfer_full_seed42" \
  --ssl_checkpoint "$EVK_OUT/ssl_seed42/encoder_q_only.pt" \
  --transfer_mode full
```

For the shared CNN transfer path, pass the matching backbone:

```bash
bash densenet_MoCo/scripts/transfer.sh "$EVK_OUT/resnet18_full_seed42" \
  --backbone resnet18 \
  --ssl_checkpoint "$EVK_OUT/resnet18_ssl_seed42/encoder_q_only.pt" \
  --transfer_mode full
```

Use `--transfer_mode frozen` for the linear probe or `partial` for classifier
plus the final DenseNet block. This path writes the standard AUC, QWK,
confusion matrix, per-class CSV, predictions and training-curve artifacts.

## 5. Local smoke

```powershell
python -m densenet_MoCo.train `
  --stage ssl `
  --train_csv "E:\Research\Medical specialty\Data\SAG_3D_DESS_v2_full\train.csv" `
  --data_root "E:\Research\Medical specialty\Data\SAG_3D_DESS_v2_full\MRI_Numpy" `
  --out_dir "output\local\densenet_MoCo\ssl_smoke" `
  --train_bs 1 --num_workers 0 --epochs 1 --max_steps 2 --seed 42
```

The server and local commands use the same model/data path. Only the local
batch, worker count and number of steps are reduced for the smoke test.

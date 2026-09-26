# DenseNet-3D + MoCo v2 Quick Start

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

The launcher uses the protocol defaults: batch 8, evaluation batch 4,
workers 8, seed 42 and BF16 AMP. Preflight runs before training.

Expected important outputs:

```text
$EVK_OUT/ssl_seed42/final.pt
$EVK_OUT/ssl_seed42/last.pt
$EVK_OUT/ssl_seed42/encoder_q_only.pt
$EVK_OUT/ssl_seed42/meta.json
```

## 4. Frozen downstream head

```bash
MOC_STAGE=downstream bash densenet_MoCo/scripts/train.sh \
  "$EVK_OUT/downstream_seed42" \
  --ssl_checkpoint "$EVK_OUT/ssl_seed42/encoder_q_only.pt"
```

This loads only `encoder_q`, freezes the DenseNet encoder and BatchNorm
statistics, and trains a new `Linear(1024,5)` head. Validation selects the
downstream `best.pt`; SSL checkpoints are selected by the declared final epoch.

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

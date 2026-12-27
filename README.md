# EViKO experiment code

This repository contains the runnable experiment code for the KOA MRI study.
The tracked project surface is intentionally limited to `code/baselines`,
`code/eviko_conv`, the paper-reproduction utilities in `code/ensemble`,
`data/`, and `pretrained/`. Model checkpoints, MRI volumes, run outputs, and
paper build products are supplied or generated outside Git.

## Environment

Use Python 3.10.12 and the CUDA 12.1 PyTorch build used by the R1 runs. On a
Linux machine with an NVIDIA driver:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The `requirements.txt` pins the Python packages used by baselines, EViKO-Conv,
ensemble analysis, and figure generation. GPU drivers and CUDA runtime support
must be installed by the server administrator.

## Data and pretrained weights

Patient MRI data is not distributed in this repository. Place the authorized
dataset on the server and set paths explicitly. The R1 CSV used by the paper
has SHA256
`b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`.
The expected CSV columns are `id`, `side`, `mri_path`, `kl_grade`, and
`subset`; MRI samples are `.npz` files with key `data` and volume shape
`(120, 160, 160)`.

For the shared baseline config, set:

```bash
export EVK_DATA_DIR=/absolute/path/to/data
export EVK_CSV=/absolute/path/to/data/unified_xray_mri_label.csv
export EVK_DATA_ROOT=/absolute/path/to/data/SAG_3D_DESS_v2_full/MRI_Numpy
export EVK_PRETRAINED_DIR=/absolute/path/to/pretrained
export EVK_VITB=/absolute/path/to/pretrained/vit_base_patch16_224_in21k.pth
```

3DINO weights are gated by the publisher. Read [`pretrained/README.md`](pretrained/README.md),
accept the Hugging Face model terms with your account, and download the
checkpoint to the server. Do not commit MRI data, labels, or model weights.

## Experiment code

### Shared baselines

The common R1 runner and model-specific entrypoints are in `code/baselines/`.
Start with [`code/baselines/README.md`](code/baselines/README.md) for the
model list and protocol notes. For a baseline, run its module from that
directory, for example:

```bash
cd code/baselines
python -m densetransformer_3dino.train \
  --data_pipeline ijepa_r1 --mode ordinal --seed 42 \
  --pretrained_path /absolute/path/to/pretrained/3dino_vit_weights.pth \
  --out_dir /absolute/path/to/output/3dino_seed42
```

MoCo pretraining and transfer entrypoints are under
`code/baselines/densenet_MoCo/`; their local quickstart documents the exact
commands and checkpoint contract.

### EViKO-Conv

From the repository's `code/` directory, `eviko_conv.train` exposes the
inflated ViT and 3DINO model variants:

```bash
cd code
python -m eviko_conv.train --backbone vit_3dino \
  --pretrained_path /absolute/path/to/pretrained/3dino_vit_weights.pth \
  --csv_path /absolute/path/to/data/unified_xray_mri_label.csv \
  --data_root /absolute/path/to/data/SAG_3D_DESS_v2_full/MRI_Numpy \
  --out_dir /absolute/path/to/output/eviko_conv_run
```

### IJCAI ensemble and figures

`code/ensemble/` keeps the current paper pipeline and figure scripts. The
seven-candidate ensemble expects the saved seed 42–46 run folders (including
the h030 EViKO runs) under a checkpoint directory. The h030 folders also need
their saved `test_evaluation/predictions.npz` and `test_metrics.json` artifacts.
It verifies metadata, checkpoint hashes, CSV hash, labels, and sample order.
Verified prediction caches are optional; missing cache entries are inferred
from the supplied checkpoints.

```bash
python code/ensemble/run_ijcai_h030_ensemble.py \
  --checkpoints-root /absolute/path/to/checkpoints_usable/checkpoints \
  --data-root /absolute/path/to/data \
  --csv /absolute/path/to/data/unified_xray_mri_label.csv \
  --mri-root /absolute/path/to/data/SAG_3D_DESS_v2_full/MRI_Numpy \
  --pretrained /absolute/path/to/pretrained/3dino_vit_weights.pth \
  --out-dir /absolute/path/to/output/ijcai_ensemble
```

Optional verified probability caches can be supplied with `--cache-root`.
Use `--preflight-only` to check inputs before the long search, or
`--resume-search` to continue an interrupted output directory. The search
uses patient-grouped repeated cross-validation to select recipes; the paper's
within-pool test ranking is marked exploratory in its output manifest.

`summarize_h030_paper_results.py` summarizes saved h030 seed metrics and
confusions. The DenseNet and native-PEFT visualization scripts write generated
artifacts under `output/paper_figures` by default. The combined three-model
confusion figure is produced by `plot_ijcai_confusion_matrices.py` after the
three input confusion CSVs exist. Every script accepts path overrides; run it
with `--help` for the current arguments.

## Outputs and reproducibility

Write checkpoints and generated artifacts to an external or local ignored
output directory, not into source folders. Keep the R1 split, seed, physical
batch, evaluation batch, precision, worker count, preprocessing, loss, and
validation-selected checkpoint rule fixed when reproducing a reported run.
Record source, data, and pretrained hashes with each run. Do not use test
metrics to choose checkpoints or hyperparameters.

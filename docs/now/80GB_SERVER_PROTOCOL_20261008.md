# 80GB server protocol - 2026-10-08

## Purpose and scope

This document defines the protocol for the borrowed server with one GPU
advertised as 80 GB. It is a capacity extension of the active EViKO protocol,
not permission to silently change the data split, checkpoint selection rule,
loss, or metrics.

The exact GPU model, CUDA runtime, container/virtual environment, CPU quota,
filesystem paths, and whether the GPU is a full 80 GB device or a MIG slice
must be recorded during server intake. Do not assume that a label of "80 GB"
means the same execution environment as the historical H100 80 GB host.

When artifacts and documents disagree, use this order:

1. launcher command, `meta.json`, `command.txt`, logs, and output artifacts;
2. `code/PROTOCOL.md` and the invoked source entrypoint;
3. the generated live-results table;
4. design documents.

## Canonical training protocol

Unless a run is explicitly labelled as an admission or diagnostic probe, use:

| Item | Value |
|---|---|
| physical train batch | 8 samples |
| evaluation batch | 4 samples |
| gradient accumulation | 1; disabled |
| precision | BF16 AMP |
| train workers | 8 |
| evaluation workers | 4 |
| seed | 42 by default; final multi-seed rows use 42/43/44/45/46 |
| epochs | 30 |
| early stopping | patience 10, only after epoch 25 |
| optimizer | Adam, learning rate `1e-4`, weight decay `0` |
| scheduler | OneCycleLR, max LR `3e-4`, `pct_start=0.2`, `div_factor=10`, `final_div_factor=1000`, cosine |
| gradient clipping | 1 |
| task | five-class KL classification, labels 0-4 |
| loss | focal loss, gamma `1.2` |
| checkpoint selection | validation Accuracy; retain the best-validation-QWK checkpoint separately |
| test usage | evaluate the selected checkpoint once; never select by test metrics |

`--mode ordinal` means the five KL labels in this repository. It does not by
itself mean CORAL, CORN, or an ordinal loss.

The final report for every run must retain Accuracy, QWK/Kappa, MAE, RMSE,
within-one Accuracy, macro OvR AUC, per-class AUC, macro/per-class F1,
confusion matrix, ECE/reliability data when supported, and training/validation
curves. The same checkpoint must produce the reported test metrics.

## Backbone and pretrained-weight contract

The server-side paths are placeholders until intake resolves them. Record the
absolute path and SHA256 in `meta.json` and the run manifest.

| Backbone | Expected source | Expected architecture | 3D conversion |
|---|---|---|---|
| ImageNet ViT-L | `vit_large_patch16_224_orig_in21k` | `D=1024`, depth 24, heads 16, MLP 4096 | 2D patch embedding inflated to `(12,16,16)`, positional embedding resized to 1000 patch tokens plus CLS |
| Native 3DINO | `3dino_vit_weights.pth` | native 3D ViT-L/24, `D=1024`, 24 blocks, 16 heads | native 3D checkpoint loader; use SDPA attention |
| ImageNet ViT-B controls | `vit_base_patch16_224_in21k` | `D=768`, depth 12, heads 12, MLP 3072 | existing 2D-to-3D inflation path |

Required intake checks:

- load the intended checkpoint and print detected dimensions before training;
- prove that the transformer weights came from the declared checkpoint;
- fail closed on missing files, shape mismatch, or random-init fallback;
- record data CSV path, MRI root, CSV SHA256, pretrained SHA256, source
  aggregate, Python/Torch/CUDA versions, GPU identity, and worker quota.

The ImageNet ViT-L and native 3DINO ViT-L are not interchangeable. Their
full-fine-tuning results must remain separate rows.

## Full fine-tuning gate

The current native 3DINO entrypoint is designed for frozen-backbone PEFT: its
model construction sets backbone parameters to `requires_grad=False` and its
checkpoints are trainable-only. `eviko_conv` also defaults to
`freeze_backbone=True`. Therefore a full-fine-tuning run is **blocked** until
the server-side code has an explicit, audited full-FT path.

Before launching either full-FT family, the admission artifact must prove:

- the backbone has trainable parameters;
- the optimizer includes the backbone parameters;
- the checkpoint contains enough state to resume the full model;
- the trainable parameter count is the expected full-model count;
- a one-epoch BF16 forward/backward/checkpoint smoke passes without OOM or
  non-finite loss;
- validation/test code can rebuild the same full model from `meta.json`.

Do not work around this gate by calling a frozen-adapter run "full
fine-tuning". If the B8 full-FT smoke fails, record `BLOCKED` and ask whether
the batch protocol may be amended; do not silently change batch size or add
gradient accumulation to a final result.

## Concurrency policy

The scientific default is one training process at a time. This is mandatory
for full fine-tuning and for any run whose memory or CPU usage has not been
measured on this server.

The 80 GB device may support two PEFT processes, but this is an operational
option, not an assumption. Enable it only after both processes pass admission:

1. measure peak reserved memory for each exact method/configuration;
2. reserve at least 15-20% of physical GPU memory for allocator variance and
   evaluation/checkpoint spikes;
3. verify that the sum of measured peaks remains below the reservation;
4. check CPU, RAM, disk I/O, and DataLoader worker pressure;
5. use separate output directories, logs, PIDs, and run manifests;
6. record the concurrency profile in each run's metadata.

Start with at most two PEFT processes. Do not run full-FT beside PEFT, and do
not increase to three or more processes merely because `nvidia-smi` shows free
memory. If concurrent runs use a different worker count, treat that as a
declared protocol variant and do not silently pool it with the serial anchor.

Parallelism must never share a checkpoint directory or allow two controllers
to write the same aggregate table. A single coordinator should own the queue;
each trainer must have a unique run directory and a durable `command.txt`.

## Resume and artifact contract

Every accepted run must write, at minimum:

- `command.txt`, `meta.json`, source/data/pretrained hash manifest;
- `last.pt` with model, optimizer, scheduler, and RNG state;
- `best_acc.pt` and `best_kappa.pt` when the entrypoint supports both;
- separate test metrics, predictions/probabilities, confusion matrix, and
  curves;
- peak-memory and trainable-parameter records;
- a final status that distinguishes `COMPLETE`, `BLOCKED`, `FAILED`, and
  `USER_STOPPED`.

Resume only from the same run directory and the same source/config/data
manifest. A changed source aggregate, worker count, batch, or checkpoint
selection rule requires a new run directory.

## Startup checklist on the borrowed server

Before the first scientific run, save the output of:

```bash
nvidia-smi
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
git rev-parse HEAD
sha256sum <csv> <vitl_checkpoint> <3dino_checkpoint>
```

Then run the repository's relevant source/preflight and one-epoch admission
checks. The exact CSV, MRI root, pretrained paths, virtual environment, and
launcher arguments must be checked or supplied by the server operator before
any queue is started.

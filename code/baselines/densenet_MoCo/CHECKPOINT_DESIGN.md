# 3D CNN + MoCo v2 Checkpoint Design

Status: implementation specification. The described SSL and transfer
checkpoint paths are implemented for DenseNet121, ResNet18, MobileNetV2, and
EfficientNet-B0.

## 1. Package scope

This package is isolated from the supervised DenseNet baseline. The supervised
implementation and its checkpoint behavior must remain unchanged.

Proposed package layout:

```text
code/baselines/densenet_MoCo/
    __init__.py
    train.py          # SSL CLI entry point
    scripts/
        train.sh      # reproducible launcher
    src/
        __init__.py
        backbones.py  # shared feature contract and CNN registry
        model.py      # projectors, frozen head, and MoCo wrapper
        data.py       # two-view MRI dataset and transforms
        engine.py     # SSL loop, EMA, queue and memory logging
        memory.py     # allocated/reserved CUDA peak tracker
        checkpoint.py # MoCo checkpoint save/load and validation
    CHECKPOINT_DESIGN.md
    RUNNING.md
    tests/
        test_model_contract.py
        test_batchnorm_policy.py
        test_memory.py
        test_queue_update.py
        test_checkpoint_roundtrip.py
```

The repository uses mostly lowercase package names. The requested folder name
`densenet_MoCo` is retained here, but `densenet_moco` would be more portable for
Python imports on case-sensitive systems.

## 2. BatchNorm policy for SSL

The DenseNet-3D backbone keeps its existing BatchNorm3d layers. The first
single-GPU MoCo run uses this policy:

| Component | Policy | Reason |
|---|---|---|
| `encoder_q` | `train()`, gradients enabled | Query parameters learn from InfoNCE. |
| `encoder_k` | `train()`, gradients disabled | Key parameters are EMA targets; key BN buffers still observe `view_k`. |
| Query BN buffers | Updated normally | DenseNet is trained from scratch in SSL. |
| Key BN buffers | Updated normally from `view_k` | This matches the momentum-encoder pattern without treating buffers as EMA parameters. |
| EMA | Parameters only | The key encoder remains a delayed copy of query weights. |
| SyncBatchNorm | Disabled on single GPU | There is no cross-device batch to synchronize. |
| Downstream encoder | `eval()` and frozen | Prevents downstream data from changing frozen BN statistics. |

`torch.no_grad()` on the key forward prevents gradients, but it does not stop
BatchNorm running-statistics updates. The key encoder state must therefore save
all BatchNorm buffers.

The implementation must not silently replace BatchNorm3d with GroupNorm or
InstanceNorm in the baseline run. Such a change would alter the DenseNet
architecture and should be a separate ablation.

## 3. Checkpoint payload

The checkpoint must use an explicit semantic schema rather than relying only on
one opaque MoCo wrapper state dictionary:

```text
{
    "schema_version": 1,
    "method": "moco_v2",
    "epoch": int,
    "global_step": int,

    "encoder_q": encoder_q.state_dict(),
    "encoder_k": encoder_k.state_dict(),
    "projector_q": projector_q.state_dict(),
    "projector_k": projector_k.state_dict(),

    "queue": queue.float(),
    "queue_ptr": int,
    "queue_update_count": int,

    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict() or None,
    "scaler": scaler.state_dict() or None,

    "ema": {
        "momentum": float,
        "schedule": str,
        "current_value": float
    },

    "moco_config": {
        "backbone": "<canonical backbone>",
        "feature_dim": 0,
        "encoder_kwargs": {...},
        "projection_dim": 128,
        "queue_size": 4096
    },
    "model_config": {...},
    "rng_state": {...},             # includes the DataLoader generator
    "config": {...},
    "provenance": {...}
}
```

The key encoder is the EMA state. A separate third copy of EMA weights is not
needed. The EMA section stores the momentum schedule and current value so that
resume behavior is deterministic.

The queue must be detached, normalized, stored in FP32, and validated on load:

```text
queue shape: (projection_dim, queue_size) = (128, 4096)
queue_ptr:   0 <= queue_ptr < queue_size
```

The queue used to compute logits must be cloned before in-place enqueue:

```text
negative_logits = q @ queue.clone().detach()
```

## 4. Checkpoint files

Each SSL output directory should contain:

```text
output/.../densenet_MoCo/<run_id>/
    last.pt                 # resume checkpoint
    final.pt                # fixed predeclared final epoch
    encoder_q_only.pt       # downstream transfer artifact
    meta.json               # run summary and reproducibility record
    checkpoint_manifest.json
    training_log.txt
```

The primary SSL checkpoint is `final.pt` from a predeclared epoch. It must not
be selected using downstream validation labels. `last.pt` is for interruption
and resume only.

`encoder_q_only.pt` must record the source `final.pt` path and SHA-256 so the
downstream experiment can be traced back to the complete SSL checkpoint.

## 5. `meta.json` contract

Every run must write a `meta.json` containing at least:

```text
{
    "model_name": "<backbone>_moco",
    "method": "moco_v2",
    "model_kwargs": {"backbone": "<canonical backbone>", ...},
    "moco_config": {...},
    "config": {...},
    "seed": 42,
    "environment": {
        "python": "...",
        "torch": "...",
        "torchvision": "...",
        "torchio": "...",
        "cuda_runtime": "...",
        "cudnn": "...",
        "gpu_name": "..."
    },
    "data": {
        "csv_path": "...",
        "csv_sha256": "...",
        "dataset_manifest_sha256": "...",
        "train_count": 0
    },
    "source": {
        "source_sha256": "...",
        "included_paths": []
    },
    "peak_vram": {
        "allocated_gb": 0.0,
        "reserved_gb": 0.0,
        "allocated_bytes": 0,
        "reserved_bytes": 0
    },
    "selected_checkpoint": {
        "name": "final.pt",
        "path": "...",
        "sha256": "...",
        "epoch": 0
    }
}
```

The CSV hash records split and label/path metadata. A dataset manifest hash is
also required when the underlying MRI files are external to the repository.

## 6. Memory measurement contract

The existing supervised memory helper is insufficient for MoCo because it:

1. Returns only `max_memory_allocated`, not `max_memory_reserved`.
2. Assumes one supervised input/target pair rather than two MRI views, a key
   encoder, a queue, and an EMA update.
3. Uses the legacy autocast path and does not explicitly enforce the official
   BF16 protocol.

The SSL CLI now saves `last.pt` after every epoch and supports `--resume`.
Resume restores the query/key/projector states, queue, queue pointer, optimizer
and captured Python/NumPy/Torch/CUDA/DataLoader-generator RNG state. Worker
augmentation streams are not promised to be bit-identical after restart.

The MoCo engine must reset peak statistics before the measured run and read both
values after `torch.cuda.synchronize()`:

```text
torch.cuda.reset_peak_memory_stats(device)
...
torch.cuda.synchronize(device)
allocated = torch.cuda.max_memory_allocated(device)
reserved = torch.cuda.max_memory_reserved(device)
```

## 7. Required checkpoint tests

Before a GPU run, tests must verify:

1. Checkpoint roundtrip preserves q/k encoders and both projectors.
2. BatchNorm running statistics are present in both encoder state dictionaries.
3. Queue values and pointer are restored exactly.
4. Optimizer, scheduler and EMA schedule resume correctly.
5. RNG state is restored when exact resume is requested.
6. `encoder_q_only.pt` loads without projector, key encoder or queue.
7. Metadata contains both allocated and reserved peak memory fields.
8. A mismatched queue size or model configuration is rejected clearly.

## 8. Downstream transfer contract

`train_transfer.py` is the benchmark path for the SSL-initialized encoder. It
reuses `common.runner` so frozen linear probing, partial fine-tuning and full
fine-tuning share the existing validation/checkpoint/metric contract:

- `frozen`: only the feature-dimension-specific five-class Linear head is
  trainable; encoder and BatchNorm stay eval.
- `partial`: classifier plus the final feature groups for the selected CNN are
  trainable; frozen BatchNorm layers stay eval.
- `full`: the complete encoder and classifier are trainable.
- every mode writes validation-selected `best_acc.pt` and `best_kappa.pt`,
  standard test metrics/artifacts and `last.pt` for resume.

The legacy `train.py --stage downstream` frozen-head path remains available and
is not redirected, so old commands keep their behavior. It is not the primary
path for final benchmark rows because it has the smaller legacy artifact set.

The common runner now stores process RNG and the train DataLoader generator in
`last.pt` and restores them on resume. Worker-local RNG state and backend GPU
behavior remain best effort, so resume is reproducible-by-contract but not
promised bitwise identical.

# Local 3DINO no-DenseBus R1 reproduction

Status: local environment prepared on 2026-11-07. The seed-42 batch-4 pilot
completed on 2026-11-08. The seed-43 accumulation pilot was stopped after E8,
resumed from E8, stopped after E15, and resumed again at E16 on 2026-11-08;
training is active and test evaluation is pending.

The original batch-8 seed-42 run was stopped by the user after E1 completed and
E2 had started, because Windows shared GPU memory made the run unacceptably
slow. It was launched under `output/local_3dino_no_densebus_r1_main2/` and has
no final test evaluation; do not add it to the results table. The completed
batch-4 seed-42 pilot is summarized in section 8; seed 43 is a separate
gradient-accumulation pilot.

## 1. Exact target

The target is the existing structural ablation:

`3dino_dual_adapter_no_densebus_r1_seed42`

It keeps both v3-legacy adapters:

- pre adapter: convolutional channel branch;
- post adapter: convolutional spatial branch.

It removes DenseBus/history input and uses no prompt path. This is the
`two_adapters_no_densebus` structural variant in
`code/experiments/3dino_adapter_structural_r1/`, not a new architecture.

The phrase `seed 42-36` was interpreted as the previously used seed range
`42-46`. The initial local trial used seed 42; seed 43 is a separate
accumulation pilot and uses a modified physical-batch protocol.

## 2. Local environment

The new environment is `.venv/` and is intentionally separate from the deleted
`.runtime80/` tree. The pinned family matches the 20GB protocol environment:

- Python 3.12 local interpreter;
- PyTorch 2.3.1 + CUDA 12.1 wheel;
- torchvision 0.18.1 + CUDA 12.1;
- torchaudio 2.3.1 + CUDA 12.1;
- NumPy 1.26.4;
- pandas 2.3.3;
- SciPy 1.15.3;
- scikit-learn 1.7.2;
- einops 0.8.1;
- focal-loss-torch 0.1.2;
- TorchIO 0.21.0;
- matplotlib, seaborn and tqdm.

Install with:

```powershell
powershell -ExecutionPolicy Bypass -File .\code\setup_local_20gb_env.ps1
```

The setup script fails if `-Recreate` is requested, rather than deleting an
existing environment implicitly.

## 3. R1 protocol used by the launcher

| Item | Value |
|---|---|
| data pipeline | `ijepa_r1` |
| task mode | `ordinal`, five KL classes |
| train batch | 8 |
| evaluation batch | 4 |
| workers | 4 train; 2 validation/test through the common loader |
| accumulation | none |
| precision | BF16 AMP |
| epochs | 30 |
| patience | 10 |
| early-stop floor | epoch 25 |
| optimizer | Adam, learning rate `1e-4`, weight decay `0` |
| scheduler | OneCycleLR, max LR `3e-4`, `pct_start=0.2` |
| gradient clip | 1 |
| loss | focal, gamma `1.2` |
| checkpoint selection | validation Accuracy; test only after selection |

The local GPU is an RTX 4060 Laptop with approximately 8 GB VRAM. The server
artifact used approximately 7.39 GB allocated and 8.07 GB reserved for this
configuration, so local batch-8 admission is close to the hardware limit. The
launcher defaults to batch 8 and does not silently lower it. Its explicit
`-TrainBatch` override is for local feasibility pilots; any value other than 8
changes the training protocol and is not an R1-equivalent result. A CUDA OOM is
an admission result, not a protocol-preserving completed run.

## 4. Data and pretrained files

Expected local paths:

```text
data/unified_xray_mri_label.csv
data/SAG_3D_DESS_v2_full/MRI_Numpy/
pretrained/3dino_vit_weights.pth
```

The local CSV currently matches the validated SHA256:

`b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`

Before execution, verify that the full MRI inventory is present and that the
pretrained checkpoint hash matches the intended 3DINO artifact. The launcher
checks paths but does not silently substitute missing data or weights.

An earlier attempt stopped because the MRI upload was incomplete and is marked
with `FAILED` under `output/local_3dino_no_densebus_r1/`. A later launcher
attempt was stopped by PowerShell's native-stderr handling; the launcher now
separates stdout/stderr and checks the Python exit code. The stopped run
contains E1 checkpoints and partial E2 state, but no
`test_evaluation/test_metrics.json`; it is not a completed experiment.

## 5. Commands

Dry-run command generation:

```powershell
powershell -ExecutionPolicy Bypass -File .\code\run_local_3dino_no_densebus_r1.ps1
```

Run seed 42:

```powershell
powershell -ExecutionPolicy Bypass -File .\code\run_local_3dino_no_densebus_r1.ps1 -Execute
```

Resume a valid interrupted run:

```powershell
powershell -ExecutionPolicy Bypass -File .\code\run_local_3dino_no_densebus_r1.ps1 -Execute -Resume
```

Run a later seed only after seed 42 has been audited:

```powershell
powershell -ExecutionPolicy Bypass -File .\code\run_local_3dino_no_densebus_r1.ps1 -Seed 43 -Execute
```

Explicit batch-size feasibility pilot (not the official batch-8 protocol):

```powershell
powershell -ExecutionPolicy Bypass -File .\code\run_local_3dino_no_densebus_r1.ps1 `
  -TrainBatch 4 `
  -OutRoot .\output\local_3dino_no_densebus_r1_bs4_pilot_retry `
  -Execute
```

Outputs are written under:

`output/local_3dino_no_densebus_r1/3dino_dual_adapter_no_densebus_r1_seed42/`

## 6. Expected artifacts

The successful run should contain:

- `best_acc.pt`;
- `last.pt`;
- `meta.json`;
- `training_log.txt`;
- `training_curves.png`;
- `test_evaluation/test_metrics.json`;
- `test_evaluation/predictions.npz`;
- test confusion/per-class artifacts;
- `trainable_only.pth`;
- `dense_weight_scalars.json`.

The current common runner saves test inference but not per-sample validation
inference. Validation metrics and curves are still saved. A separate val
inference evaluator is needed if this local run is later used for ensemble
tuning.

## 7. Validation checklist

Before treating the local run as a reproduction, compare:

1. `meta.json` protocol and `model_kwargs` with the server artifact;
2. CSV SHA256 and dataset split counts;
3. 3DINO checkpoint SHA256 and pretrained-load audit;
4. trainable parameter count, expected `2,795,605`;
5. peak VRAM and whether batch 8 completed;
6. validation-selected checkpoint provenance;
7. test metrics and prediction array shapes;
8. source snapshot/hash if comparing numbers to the server.

The server reference run reported approximately 7.39 GB peak allocated VRAM,
`67.67%` test Accuracy and `0.8188` test QWK. These are reference artifacts,
not targets that may be used to select a local checkpoint.

## 8. Batch-4 seed-42 local pilot (2026-11-08)

The user asked to try a smaller batch after the batch-8 local run was stopped
for slow execution with shared GPU memory use. The launcher accepts an
explicit `-TrainBatch` argument and still defaults to 8.

- Pilot output: `output/local_3dino_no_densebus_r1_bs4_pilot_retry/`.
- Config: same seed-42 model/data/optimizer/AMP settings, train batch 4,
  evaluation batch 4, 4 workers, no accumulation.
- It completed all 30 epochs and validation-selected test evaluation. The
  artifact reports test Accuracy `66.99%`, QWK `0.8175`, macro AUC `0.8940`,
  and peak allocated VRAM `4.58 GB`. It is a batch-4 pilot and must not be
  pooled with physical-batch-8 results or reported as a strict R1 reproduction.
- At the first live check, the CUDA process showed about 5.19 GiB dedicated
  and 0.64 GiB shared/non-local GPU memory; `nvidia-smi` showed about 5.3/8.2
  GiB and 75% GPU utilization. Three 10-second samples showed the shared value
  stable. Shared allocation is present, but these readings do not show
  pressure-driven spill from exhausting dedicated VRAM.
- A later live check showed 86°C and `SW Thermal Slowdown: Active`. Therefore
  pilot throughput cannot yet be attributed to batch size or memory use alone;
  the laptop GPU is also thermally limiting performance.
- `output/local_3dino_no_densebus_r1_bs4_pilot/` is an interrupted startup
  attempt with no completed epoch; ignore it.

## 9. Seed-43 gradient-accumulation pilot (resumed at E16)

The user requested seed 43 with physical microbatch 4 and accumulation over
two microbatches, targeting an effective batch of 8. The user first stopped
the run after E8, then requested continuation. It resumed from E8 and was
stopped again after E15 while E16 was underway. The user requested continuation
again, and the run has resumed from E15 and is now training E16. Test evaluation
is still pending. The output is separate:

`output/local_3dino_no_densebus_r1_bs4_accum8_pilot/3dino_dual_adapter_no_densebus_r1_seed43/`

The common trainer now accepts `--grad_accum_steps` (default `1`, preserving
prior behavior). This run uses `--train_bs 4 --grad_accum_steps 2`. It weights
each microbatch mean loss by its sample count within the accumulation window,
clips gradients once per optimizer update, and advances OneCycleLR once per
optimizer update. With 5,698 training examples this yields 713 optimizer
updates per epoch, matching a physical-batch-8 loader including its final
partial batch.

The run resumed from the completed E8 checkpoint (checkpoint epoch index 7)
and restarted at E9. After the second stop, `last.pt` held the completed E15
checkpoint (zero-based epoch index 14) with model, optimizer, scheduler, and
RNG state; E16's earlier batch-0 attempt was partial. The current attempt
loaded that E15 checkpoint and restarted at E16, confirmed by the new E16
batch-0 log entry. The previous stop records are retained in
`interrupted_previous.txt` and a timestamped `interrupted_*.txt` file. The
launcher archives each `FAILED` marker under a unique name when resuming.

Accumulation approximates a physical batch of 8 but does not exactly reproduce
it: worker augmentation streams, dropout RNG grouping, and floating-point
summation order can differ. It is suitable for this no-DenseBus/no-prompt
focal-loss run because its loss has no cross-example metric mining. The common
trainer rejects accumulation when DA-VPT metric loss is enabled because that
objective depends on the physical batch composition.

Launch command:

```powershell
powershell -ExecutionPolicy Bypass -File .\code\run_local_3dino_no_densebus_r1.ps1 `
  -Seed 43 `
  -TrainBatch 4 `
  -GradAccumSteps 2 `
  -OutRoot .\output\local_3dino_no_densebus_r1_bs4_accum8_pilot `
  -Execute
```

This pilot preserves R1 preprocessing, loss, optimizer, schedule, epochs,
checkpoint selection, and evaluation; the physical batch and optimizer update
grouping differ from strict R1. Report it separately from physical-batch-8 runs.

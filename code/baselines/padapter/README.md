# PAdapter on native 3DINO

This folder adapts the public PAdapter bottleneck module to the frozen native
3DINO ViT-L/24 backbone and the shared MRI training runner.

## Architecture

The upstream image configuration is retained: `x_p` concatenation,
`add` prompt learning, `p_a_m` insertion before MHSA, bottleneck 32, and the
upstream `lora` initialization. For 3DINO, each of the 24 blocks receives a
position-specific bottleneck prompt for 1001 tokens (CLS + 1000 volume patches)
at embedding width 1024. The prompt is fused inside the adapter bottleneck; it
does not add tokens to the MHSA sequence. The 3DINO backbone is frozen, with a
five-class CLS head and PAdapter modules trainable.

The intended runs use the standard R1 protocol: physical batch 8, evaluation
batch 4, workers 4/2, BF16, 30 epochs, seeds 42–46, and the shared
validation-Accuracy checkpoint selection. Run the five seeds serially. See the
campaign and handoff docs for server path checks and the full command.

## Commands

Run the requested local validation-only smoke (batch 2):

```powershell
.\.venv\Scripts\python.exe code\baselines\padapter\smoke.py
```

Run the synthetic R1 admission pass (batch 8 BF16, no data access):

```bash
PYTHONPATH="$EVK_ROOT/code/baselines:$EVK_ROOT/code" \
  "$EVK_PYTHON" "$EVK_ROOT/code/baselines/padapter/preflight_r1.py" \
  --pretrained_path "$EVK_DINO" --batch 8
```

Example command for seed 42 with the shared R1 runner:

```bash
PYTHONPATH="$EVK_ROOT/code/baselines:$EVK_ROOT/code" \
  "$EVK_PYTHON" "$EVK_ROOT/code/baselines/padapter/train.py" \
  --csv_path "$EVK_CSV" --data_root "$EVK_DATA_ROOT" \
  --pretrained_path "$EVK_DINO" --out_dir "$EVK_OUT_ROOT/native_3dino/3dino_padapter_r1_seed42" \
  --data_pipeline ijepa_r1 --mode ordinal --seed 42 \
  --train_bs 8 --eval_bs 4 --num_workers 4 --grad_accum_steps 1 \
  --epochs 30 --patience 10 --min_epochs_before_early_stop 25 \
  --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 --weight_decay 0 \
  --focal_gamma 1.2 --grad_clip 1 --early_stop_metric accuracy --amp
```

Repeat the command for seeds 43–46, changing the seed argument and using a
distinct output directory for each seed. The campaign document contains the
full serial loop.

See [UPSTREAM.md](UPSTREAM.md) for source provenance.

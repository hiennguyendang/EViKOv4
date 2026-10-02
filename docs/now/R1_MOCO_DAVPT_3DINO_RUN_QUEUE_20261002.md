# R1 MoCo, DA-VPT, and native 3DINO run queue

Decision date: 2026-10-02

## Scope

This document is the implementation and execution plan for the requested R1
runs. The current work was done on the local checkout only:

- no server CSV, MRI data root, pretrained checkpoint, or server Python
  environment was validated locally; existing local docs/logs were used only
  as planning references;
- no GPU job, pilot, admission smoke, or test evaluation was started;
- every server path and hash must be resolved by the server-side preflight
  before a scientific run is admitted;
- ETA values below are estimates from existing local logs/artifacts, not new
  measurements on the target server.

The existing project source-of-truth order still applies:

1. run command, `meta.json`, logs, and output artifacts;
2. `code/PROTOCOL.md` and the invoked source;
3. generated live results;
4. design documents.

## User decisions fixed here

### DenseNet MoCo transfer seeds

DenseNet full fine-tuning seeds `43/44/45/46` all reuse the existing DenseNet
MoCo E100 seed-42 query-encoder checkpoint. The downstream seed changes only
the supervised fine-tuning RNG/configuration; MoCo is not repeated for each
downstream seed.

### DA-VPT naming and dependency

The requested names are interpreted directly from the local DA-VPT design:

- `D1`: selected coefficient, `ml_last_n=1`, `task_grad_to_prompt=on`,
  `last_prompt_to_head=on`;
- `E2`: selected coefficient, `ml_last_n=6`, task gradient on, prompt-to-head
  off;
- `E3`: selected coefficient, `ml_last_n=9`, task gradient on, prompt-to-head
  off.

`E2` and `E3` do not inherit the prompt-to-head decision from `D1`.

### cWinner

`cWinner` is resolved only after the R1 seed-42 `B1_c025`, existing/validated
`B2_c050`, and `B3_c075` candidates are available. The agreed screening
selector is mean test Accuracy; with one seed in this gate, this is the seed-42
test Accuracy. This is a routing decision for the exploratory queue, not a
replacement for validation-selected final reporting.

### CNN MoCo horizon

ResNet18 and MobileNetV2 first receive a short server-side MoCo pilot for
memory and throughput. The pilot is not a scientific pretraining result. A
comparable final run uses the same E100 MoCo horizon as DenseNet after the
pilot confirms admission. EfficientNet-B0 support is implemented in the shared
code, but its MoCo and downstream runs are not added to this immediate queue.

### Custom above-winner run

The exact architecture is intentionally deferred until the DA-VPT winner is
selected. No command or checkpoint may be invented for this row before that
decision. Once fixed, the same configuration is planned for seeds
`42/43/44/45/46`.

## Fixed R1 supervised protocol

Unless a run's source document explicitly defines a different method factor,
use the current 20 GB R1 supervised contract:

| Setting | Value |
|---|---:|
| train/eval physical batch | `8 / 4` |
| AMP | BF16 |
| workers | `4` in the current migration commands |
| epochs | `30` |
| early-stop patience | `10` |
| early-stop floor | no stop before E25 |
| optimizer | Adam |
| learning rate | `1e-4` |
| OneCycle max LR | `3e-4` |
| OneCycle `pct_start` | `0.2` |
| weight decay | `0` |
| gradient clip | `1` |
| focal gamma | `1.2` |
| seed | row-specific; omitted means `42` |
| checkpoint selector | validation Accuracy; retain validation-QWK checkpoint too |

Every completed supervised row must retain the existing metric/artifact
contract: Accuracy, QWK, MAE, RMSE, off-by-one Accuracy, macro/per-class AUC,
macro/per-class F1, confusion matrix, probabilities/predictions, ECE or
reliability artifacts, training curves, trainable parameter count, peak VRAM,
validation history, and provenance. Test is run only after the validation
checkpoint is selected.

## Queue and priority

The order below is serial because the target server runs one GPU job at a time.

| Priority | Requested run | Seed(s) | Dependency | Status |
|---:|---|---|---|---|
| 1 | DenseNet121 MoCo E100 + full fine-tuning | 43/44/45/46 | shared E100 seed-42 encoder | queued |
| 2 | 3DINO weighted-sum DA-VPT `B1_c025` | 42 | native 3DINO R1 preflight | queued |
| 3 | 3DINO weighted-sum DA-VPT `B3_c075` | 42 | native 3DINO R1 preflight | queued |
| 4 | 3DINO weighted-sum DA-VPT `D1_cWinner` | 42 | B1/B2/B3 cWinner decision | blocked until cWinner |
| 5 | 3DINO weighted-sum DA-VPT `E2_ml_last6_cWinner` | 42 | B1/B2/B3 cWinner decision | blocked until cWinner |
| 6 | 3DINO weighted-sum DA-VPT `E3_ml_last9_cWinner` | 42 | B1/B2/B3 cWinner decision | blocked until cWinner |
| 7 | 3DINO native SSF | 42 | native 3DINO R1 preflight | queued |
| 8 | 3DINO native ConvPass | 42 | native 3DINO R1 preflight | queued |
| 9 | ResNet18 MoCo admission pilot | 42 | shared MoCo code | server pilot |
| 10 | ResNet18 MoCo E100 + full fine-tuning | 42 | pilot passes | pending pilot |
| 11 | MobileNetV2 MoCo admission pilot | 42 | shared MoCo code | server pilot |
| 12 | MobileNetV2 MoCo E100 + full fine-tuning | 42 | pilot passes | pending pilot |
| 13 | 3DINO custom above-winner | 42/43/44/45/46 | exact winner config | deferred |

The native SSF/ConvPass rows are placed after the DA-VPT coefficient gate so
the main benchmark and its method comparisons are not mixed with the
cWinner-dependent branch. They can be moved earlier if the server queue is
being optimized for runtime rather than scientific dependency.

## Exact model factors

### DenseNet MoCo full fine-tuning

Use the existing E100 query encoder from seed 42. Do not pretrain MoCo again
for seeds 43--46. Downstream uses the common supervised runner through
`code/baselines/densenet_MoCo/train_transfer.py`:

```text
--backbone densenet121
--ssl_checkpoint <E100 seed-42>/encoder_q_only.pt
--transfer_mode full
--data_pipeline ijepa_r1
--seed 43|44|45|46
```

The downstream run is full fine-tuning, not the legacy frozen-head stage.
Partial/frozen modes remain available for controls but are not part of this
request.

### DA-VPT B1 and B3

Both are native 3DINO ViT-L/24, full-history DenseBus weighted sum, v3-legacy
adapters, five prompts, five guided prompts, mean ML pooling, task gradient on,
and prompt-to-head off. Only the coefficient changes:

```text
--model_variant adapter
--dense_mix weighted_sum
--window 0
--adapter_mode v3_legacy_exact
--prompt_mode davpt
--num_prompts 5
--guided_prompts 5
--use_prompt_ml
--ml_pool mean
--ml_last_n 1
--task_grad_to_prompt on
--last_prompt_to_head off
--prompt_head_mode cls
--ml_beta 0.025 --ml_lambda 0.025   # B1_c025
--ml_beta 0.075 --ml_lambda 0.075   # B3_c075
```

The common command prefix is:

```bash
python -u -m densetransformer_3dino.train \
  --csv_path <R1 CSV> \
  --data_root <R1 MRI root> \
  --data_pipeline ijepa_r1 \
  --pretrained_path <native 3DINO checkpoint> \
  --mode ordinal --epochs 30 --train_bs 8 --eval_bs 4 \
  --num_workers 4 --lr 1e-4 --max_lr 3e-4 --pct_start 0.2 \
  --patience 10 --min_epochs_before_early_stop 25 \
  --grad_clip 1 --weight_decay 0 --focal_gamma 1.2 \
  --loss focal --early_stop_metric accuracy --amp --seed 42
```

### D1, E2, and E3 after cWinner

Replace the coefficient pair in the B command with the selected `cWinner`.

`D1_cWinner`:

```text
--ml_last_n 1
--task_grad_to_prompt on
--last_prompt_to_head on
```

`E2_ml_last6_cWinner`:

```text
--ml_last_n 6
--task_grad_to_prompt on
--last_prompt_to_head off
```

`E3_ml_last9_cWinner`:

```text
--ml_last_n 9
--task_grad_to_prompt on
--last_prompt_to_head off
```

No E2/E3 command is allowed to copy `last_prompt_to_head=on` from D1.

### Native 3DINO SSF

The new `ssf_3dino` model variant uses the native 3DINO checkpoint and
ViT-L/24 blocks. The frozen backbone is executed with native SDPA attention.
Only SSF scale/shift parameters and the five-class head are trainable.

```bash
python -u -m densetransformer_3dino.train \
  ...R1 common arguments... \
  --model_variant ssf_3dino --seed 42 \
  --out_dir <R1 output>/ours/3dino_ssf_seed42
```

The implementation is in
`code/baselines/densetransformer_3dino/src/native_peft.py`. It adapts the
existing SSF placements around native attention/MLP operations rather than
using the old ViT-B/12-block implementation.

### Native 3DINO ConvPass

The new `convpass_3dino` variant uses native ViT-L/24 blocks, native 1000-token
3D patch layout, pre/post ConvPass bypasses, and SDPA attention. The default
adapter bottleneck is `conv_dim=16`, matching the existing project settings.

```bash
python -u -m densetransformer_3dino.train \
  ...R1 common arguments... \
  --model_variant convpass_3dino --conv_dim 16 --seed 42 \
  --out_dir <R1 output>/ours/3dino_convpass_seed42
```

This is a native-3DINO port of the existing project ConvPass design. It must
not be reported under the old ViT-B ConvPass row.

## Shared MoCo implementation

The old package was DenseNet-specific. It now has a feature-encoder registry:

| CLI backbone | Existing source model | Feature dimension source |
|---|---|---|
| `densenet121` | `baselines/densenet` | DenseNet classifier input |
| `resnet18` | `baselines/resnet18` | ResNet `fc.in_features` |
| `mobilenetv2` | `baselines/mobilenetv2` | MobileNet `last_channel` |
| `efficientnet-b0` | `baselines/efficientnet` | EfficientNet head channels |

The shared code is in:

- `code/baselines/densenet_MoCo/src/backbones.py`;
- `code/baselines/densenet_MoCo/src/model.py`;
- `code/baselines/densenet_MoCo/src/checkpoint.py`;
- `code/baselines/densenet_MoCo/transfer.py`;
- `code/baselines/densenet_MoCo/train.py`;
- `code/baselines/densenet_MoCo/train_transfer.py`.

The DenseNet command remains the backward-compatible default. New MoCo
checkpoints record `backbone`, encoder construction metadata, feature
dimension, queue configuration, and source checkpoint hash. Older
DenseNet-only encoder artifacts without a `backbone` field are interpreted as
`densenet121` for compatibility.

The downstream transfer wrapper supports `frozen`, `partial`, and `full`.
The requested ResNet/MobileNet scientific rows use `full`; their pilots use
the SSL stage only and are not added to the live results table.

## CNN MoCo pilot contract

The server-side pilot is intentionally short and must not be mistaken for
E100. It should use the exact R1 data pipeline and model construction, but a
predeclared short horizon such as one epoch or a bounded step count. The pilot
records:

- peak allocated and reserved VRAM;
- seconds per step and estimated seconds per epoch;
- BF16 admission;
- queue pointer/projection shapes;
- checkpoint write and resume behavior;
- source/data/checkpoint provenance.

After the pilot, compute the E100 estimate from measured throughput. Do not
silently change batch size, augmentation, queue size, temperature, momentum,
or optimizer to make a backbone fit; record any approved change as a new
protocol branch.

The planned final MoCo settings remain the DenseNet R1 recipe:

```text
physical batch: B10 where admitted by the existing MoCo recipe
queue: 4096
temperature: 0.2
EMA momentum: 0.999
optimizer: AdamW
learning rate: 1e-4
weight decay: 1e-4
horizon: total E100
AMP: BF16
```

The actual DenseNet E100 run is the reference for this estimate. ResNet and
MobileNet must use their measured pilot rate rather than inheriting the
DenseNet rate by assumption.

## ETA estimate for one serial GPU

These estimates use existing artifact runtimes where available and conservative
ranges elsewhere. They exclude server startup delays, queue contention,
failed admissions, downloads, and reruns.

| Stage | Estimate | Basis and caveat |
|---|---:|---|
| DenseNet full FT, 4 seeds | 12--14 h | Existing E100 full FT seed42 was 10,531 s; add serial overhead |
| B1/B3, 2 runs | 6--7 h | Existing R1 B2/G2 runs are about 3 h each |
| D1/E2/E3, 3 runs | 9--11 h | Same native 3DINO family; E2/E3 still need server throughput confirmation |
| native SSF + ConvPass | 5--8 h | No local GPU measurement; native 24-block estimate only |
| ResNet/MobileNet MoCo pilots | 0.7--1.5 h | Short pilots; server measurement required |
| ResNet/MobileNet final MoCo E100 | 20--32 h | Provisional range, not measured locally |
| ResNet/MobileNet full FT | 4--7 h | Provisional range from existing CNN/DenseNet supervised runs |

The immediate queue before deciding whether to promote the two CNN pilots is
approximately **33--47 h**. If both pilots are promoted to E100, the total is
approximately **55--80 h**, or about **2.5--3.5 serial server days**. The
five-seed custom winner is additional and is estimated at roughly **15--20 h**
after its exact configuration is fixed.

These are planning numbers only. On the server, replace each range with:

```text
ETA = completed scientific steps * measured seconds_per_step
       + checkpoint/evaluation overhead
       + a declared restart/admission margin
```

## Server-side admission requirements

Before any listed run starts, the server launcher must resolve and record:

1. actual Python executable and package versions;
2. CSV path and SHA256;
3. MRI root and split inventory;
4. native 3DINO checkpoint path and SHA256;
5. DenseNet E100 encoder path and SHA256 for seeds 43--46;
6. source manifest/hash for the exact checkout;
7. CUDA, BF16, free VRAM, and one-GPU ownership;
8. full command, output directory, and dependency state;
9. checkpoint provenance before any test evaluation;
10. validation-selected checkpoint before generating the test bundle.

This document intentionally does not perform these checks on the local machine.

## Acceptance and reporting rules

- A pilot is marked `PILOT_ONLY`; it does not enter the live benchmark table.
- A scientific MoCo run is complete only when `final.pt`, `last.pt`,
  `encoder_q_only.pt`, `meta.json`, `checkpoint_manifest.json`, logs, and
  provenance are present.
- A supervised run is complete only when validation checkpoint selection and
  the full test artifact bundle are present.
- Full-finetuning seeds initialized from one E100 MoCo encoder must record that
  common parent explicitly.
- B1/B2/B3 legacy/test-oracle selection must remain labeled exploratory; final
  paper claims use the declared validation protocol.
- No custom above-winner seed may run before its exact model factors are
  written into a new manifest.

## Code verification status on local machine

`compileall` succeeds for the modified MoCo and native-3DINO packages. The
existing MoCo pytest suite was not executable in the local Python environment
because it has no `torch` installation. No package was installed and no data
or checkpoint was accessed. The server environment must run:

```bash
cd code/baselines
python -m pytest -q densenet_MoCo/tests
python -m compileall -q densenet_MoCo densetransformer_3dino
```

before admitting the first new server run.

# EViKO / KOA-MRI — full project handoff 2026-07-28

> Đây là điểm vào cho một phiên/đồng nghiệp mới. Đọc file này trước, sau đó đọc
> `PROJECT_STATE.md`, `HUNGPH_LIVE_RESULTS.md`,
> `3DINO_DECISION4_ANALYSIS.md` và
> `DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md`.  
> Snapshot tại `/network-volume/hungph-data/evk`, server `hungph`; thời hạn sử
> dụng server đang kết thúc. Không có training process đang chạy lúc snapshot.
>
> **Cập nhật 2026-08-05:** dòng “không có training process” chỉ đúng với snapshot 2026-07-28. Sweep DA-VPT
> 3DINO W24 đang được tiếp tục; xem `DAVPT_3DINO_W24_SWEEP_AND_CHECKPOINT_ARTIFACTS.md` và provenance quyết
> định tập trung tại `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`.

## 0. Executive summary

Dự án phân loại **Kellgren–Lawrence grade 0–4** từ knee MRI DESS 3D. Mục tiêu
khoa học là xây PEFT architecture cho frozen ViT/3D foundation backbone và hiểu
đóng góp riêng của:

```text
backbone
  + channel/spatial Conv3D adapters
  + dense cross-layer bus
  + VPT / DA-VPT / context prompt generator
  + focal / ordinal objective
```

Kết luận hiện có:

1. DenseNet121 full fine-tune đang có test result cao nhất trong bảng exploratory:
   `67.91 Acc / 84.02 QWK / 89.92 AUC`.
2. DenseTransformer-v3 ViT-B/ImageNet-21k là canonical PEFT ImageNet control:
   `66.14 / 82.80 / 88.77`.
3. Chuỗi bridge v3→v4 cho thấy không có thay đổi v4 riêng lẻ nào tạo gain ổn
   định; full v4 ViT-B giảm mạnh còn khoảng 61.6–61.7 Accuracy. Không được kết
   luận riêng 3DINO có hại từ thất bại v4.
4. Native 3DINO + đúng v3-legacy adapter chạy được và cạnh tranh. Trong decision-4:
   - weighted W24 + focal: `66.75 Acc / 82.32 QWK / 89.05 AUC`;
   - concat W12 + ordinal: `65.95 / 82.79 / 88.78`, cân bằng KL1/KL4 tốt hơn.
5. Ordinal không có main effect cố định. Nó hơi tăng Accuracy trong concat W24
   nhưng giảm 2.08 pp trong weighted W24; có interaction `loss × dense_mix`.
6. DA-VPT hiện chưa phải reproduction sát CVPR paper. Protocol/training graph
   khác nhiều; ML loss đang lớn hơn task loss và dynamic class coverage rất kém
   ở B8.
7. Context generator hiện gần static prompt: dynamic term chỉ khoảng 0.2–0.45%
   static term ở median layer; dual gate gần 0.5; `P_base` và generator bias bị
   trùng vai trò.
8. Repro concurrency controls `dual_a`, `dual_b`, `solo` fresh E1–E15 khớp
   100%, nên trên hungph source/protocol hiện tại có operational reproducibility
   tốt cho fresh run. Resume vẫn không bit-exact vì checkpoint thiếu RNG/worker
   state.
9. Bảng live giữ tên checkpoint đi kèm từng hàng. Quy tắc checkpoint/config và giới hạn diễn giải hiện hành
   được tập trung tại `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`.

---

## 1. Source of truth và reading order

Nếu tài liệu mâu thuẫn, ưu tiên:

1. command/meta/training log/test artifact trong output run;
2. `code/PROTOCOL.md`;
3. `code/update_hungph_results.py` và `docs/HUNGPH_LIVE_RESULTS.{md,csv}`;
4. source entrypoint launcher thật gọi;
5. docs thiết kế/lịch sử.

Reading order đề xuất:

| File | Dùng để làm gì |
|---|---|
| `PROJECT_HANDOFF_20260728.md` | toàn cảnh cuối cùng |
| `PROJECT_STATE.md` | fingerprint/data/source/process/audit chi tiết |
| `HUNGPH_LIVE_RESULTS.md` | bảng số mới nhất |
| `3DINO_DECISION4_ANALYSIS.md` | paired analysis 4 native-3DINO runs |
| `DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md` | paper-vs-code và prompt diagnosis |
| `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md` | lịch sử quyết định và chuỗi G1–G5/H1 hiện hành |
| `REPRODUCIBILITY_AND_DAVPT_BATCH.md` | deterministic ladder, XBM/gradient cache |
| `ORDINAL_LOSS_AND_BATCH_BALANCE_RESEARCH.md` | ordinal formulations và KOA literature |
| `V3_V4_BRIDGE_ABLATION.md` | controlled v3→v4 sequence |
| `EVIKO_V3_NOTEBOOK.md` | anatomy của notebook v3 |
| `ARCHITECTURE.md` | genealogy v1/v3/v4 |

Các doc `EVIKO_V4_LIVE_RESULTS.md`, `EVIKO_SESSION_SUMMARY.md`,
`EVIKO_V4_ALL_TESTS.md` chứa kế hoạch/số cũ; dùng để hiểu lịch sử, không dùng làm
source cuối cho metric.

---

## 2. Dataset và bài toán

### 2.1 Data fingerprint

| Thuộc tính | Giá trị |
|---|---|
| CSV | `/network-volume/hungph-data/data/unified_xray_mri_label.csv` |
| CSV SHA256 | `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a` |
| Tổng row | 8,149 |
| Split | train 5,698; val 815; test 1,636 |
| MRI root | `/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/` |
| NPZ trên root | 9,444, khoảng 31.74 GB |
| Missing path CSV | 0 |
| Sample | `.npz['data']`, `(120,160,160)`, `uint16` |
| Label | KL grade `0..4` |

Train distribution:

| KL | Count | Share | P(absent, iid B8) |
|---:|---:|---:|---:|
| 0 | 2,265 | 39.75% | 1.7% |
| 1 | 1,036 | 18.18% | 20.1% |
| 2 | 1,494 | 26.22% | 8.8% |
| 3 | 736 | 12.92% | 33.1% |
| 4 | 167 | 2.93% | 78.8% |

Chỉ khoảng 7.7% random B8 batches có đủ năm grade. Đây là đặc biệt quan trọng
cho batch-dependent metric loss; ordinary focal/CE vẫn bị imbalance nhưng không
cần đủ năm lớp trong từng batch theo cùng cách Proxy-Anchor cần positives.

### 2.2 Preprocessing/augmentation

Common and v4 loaders đọc volume, thêm channel `(1,D,H,W)`, rescale intensity
`[0,1]`. Train TorchIO transforms:

- spatial group probability 0.8: affine scale 0.9–1.1, rotation ±15°, translation
  5%, random flip;
- one intensity transform probability 0.8: noise, bias field, blur, motion hoặc
  gamma.

Val/test chỉ rescale. Augment chạy trong DataLoader workers; `num_workers` và
worker RNG là một phần protocol. Không thay sampler/augmentation/loss cùng lúc
nếu muốn causal ablation.

### 2.3 Clinical interpretation

KL là radiographic ordinal score. MRI thấy cartilage, meniscus, bone marrow
lesions, synovitis và thường được mô tả bằng MOAKS/WORMS/BLOKS. Dự án dùng MRI
để predict KL nên ordinal prior hợp lý nhưng không được coi các X-ray ordinal
papers là proof trực tiếp trên domain này.

---

## 3. Runtime environment và protocol

### 3.1 Server fingerprint

| Thuộc tính | Giá trị snapshot |
|---|---|
| Server owner/name | hungph |
| Hostname | `nb-411e9d76-247f-4d2a-a57a-d5e6a7cffa2a-65b79b95fb-sjgt6` |
| GPU physical | NVIDIA H100 80GB HBM3 |
| MIG | `3g.40gb`, UUID `MIG-03330d9a-3474-5722-a93e-f61f117c2193` |
| CPU quota | 8 CPU (`cpu.max=800000 100000`) |
| Runtime Python | `/network-volume/hungph-data/mri_venv/bin/python` 3.10.12 |
| PyTorch | 2.3.1+cu121 |
| torchvision | 0.18.1+cu121 |
| cuDNN | 8.9.2 |
| TorchIO | 0.21.0 |
| pandas/sklearn | 2.3.3 / 1.7.2 |

Launcher đặt `PYTHONPATH=/network-volume/hungph-data/evk_runtime/protocol_site:...`;
overlay có NumPy 2.2.6 và tqdm 4.67.1, còn venv base có NumPy 1.26.4. Phải lưu
cả overlay và venv khi reproduce.

### 3.2 Official run protocol

| Parameter | Value |
|---|---:|
| physical train batch | 8, no accumulation |
| eval batch | 4 |
| precision | BF16 AMP |
| train/val-test workers | 8 / 4 |
| seed | 42 |
| epoch/patience | 30 / 10 |
| optimizer | Adam, lr 1e-4, wd 0 |
| scheduler | OneCycleLR max 3e-4, pct_start .2, div 10, final_div 1000 |
| gradient clip | 1 |
| default loss | focal gamma 1.2 |
| early-stop metric | validation Accuracy |
| task | five classes 0–4 |
| AUC | macro OvR from probability of reported checkpoint |

`--mode ordinal` chỉ giữ năm KL classes; nó không bật ordinal loss.

### 3.3 SDPA change

Native 3DINO attention cũ materialize `(B,H,N,N)` và OOM. Source hiện dùng
`scaled_dot_product_attention`; float64 check cho forward/gradient sai số gần
machine precision. Nhờ SDPA, B8 3DINO chạy khoảng 7–8 GB allocated. Không quay
lại manual attention nếu không có reason.

---

## 4. Model genealogy và source map

### 4.1 GAViKO / EViKO-v1

`code/GAViKO/` và historical notebooks chứa ViT inflation, VPT/DVPT,
Awakening_Prompt/GPA, LLSA/MWSA, Prompt-CLS pooling và các PEFT baselines.
Implementation cũ có hard-coded path, checkpoint/train-loop/repro issues; dùng
để hiểu paper genealogy, không làm current experimental control.

### 4.2 DenseTransformer / EViKO-v3 canonical

Source: `code/baselines/densetransformer/src/model.py`, port từ
`code/EviKo_V3.ipynb`.

```text
Input MRI
 → inflated ViT-B patch embed (1000 patches + CLS, D=768, 12 blocks)
 → per block:
      Norm1(X)
      pre adapter: down → Conv3D → ChannelAttention → up
      frozen MHSA
      residual sum
      Norm2
      post adapter: down → Conv3D → SpatialAttention → up
      frozen FFN
      residual sum
 → final norm/pool/head → 5 logits
```

Canonical v3 configuration:

- ImageNet-21k ViT-B, frozen;
- pre `conv_channel`, post `conv_spatial`;
- dense concat all-token history, window 12/full depth;
- legacy two-stage down `D→2dp→dp`, single k3 Conv3D;
- adapter dropout 0.3, post-dropout bus;
- `center_weighted` 2D→3D inflation, RGB reduction sum;
- train adapters/adaptation params/head.

### 4.3 EViKO-v4 core

Source package `code/eviko_conv/`:

- `backbone.py`: ViT-B inflation/native 3DINO loader;
- `adapters.py`: Conv3D, Channel/Spatial Attention, multi-scale conv;
- `dense.py`: DenseBus/DenseBranch;
- `model.py`: frozen backbone spine, adapters, head, VPT hooks;
- `ext/vpt.py`: raw prompts/generator/DA-VPT helpers;
- `data.py`, `engine.py`, `train.py`, `viz.py`: runtime/evaluation;
- `losses.py`, `heads.py`: focal/ordinal/CORN.

Main v3→v4 changes:

| Axis | v3 | v4 |
|---|---|---|
| Dense mixing | concat window | learned weighted sum default |
| Bus tokens | all tokens incl. CLS | patch-only |
| Down | two-stage | single Linear |
| Conv | single k3 | three dilated k3/multiscale |
| Branch implementation | unified legacy | separated pre/post |
| Backbone | ViT-B | ViT-B or native 3DINO |

Bridge B1–B8 adds one change per stage. None restores/raises canonical v3 score
reliably; do not treat “v4” as one isolated hypothesis.

### 4.4 Native 3DINO + v3 legacy wrapper

Source: `code/baselines/densetransformer_3dino/`. It uses the **v3 adapter**, not
v4 DenseBranch, while swapping only the frozen backbone.

Checkpoint:

```text
/network-volume/hungph-data/pretrained/3dino_vit_weights.pth
SHA256 b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695
```

Detected: D=1024, depth=24, 16 heads, MLP4096, LayerScale, no register token.
358 backbone keys loaded; 16 unexpected keys are pretraining `dino_head.*` and
are intentionally discarded.

`window=0` in wrapper means use detected full depth, not disable dense. C24 is
full 24-history; C12 keeps only previous 12.

---

## 5. DenseBus mechanics and findings

Weighted mode:

\[
d_l=\sum_{j<l}\operatorname{softmax}(W_{l,:})_j a_j.
\]

Layer 0 has no history. Local adapter feature is still present; dense mix is
added/combined in bottleneck. Concat preserves individual history tensors then
projects them; weighted sum collapses history into one dp-dimensional tensor.

Checkpoint audit W24 focal/ordinal:

- normalized entropy of learned pre/post weights approximately 0.9998–1.0000;
- deviations from uniform only around 0.5–0.9% total variation.

Thus learned W currently behaves almost like uniform average of all previous
buses, not layer selection. This can wash layer-specific signals and helps
explain loss×dense interaction. It is a measured behavior, not proof weighted
sum is universally inferior.

---

## 6. VPT, DA-VPT and generator

### 6.1 Raw VPT

Each layer owns M learnable prompt tokens. They are concatenated before MHSA;
output prompt tokens are discarded. They do not directly traverse adapters,
but modify real-token attention output and therefore all later adapters/blocks.

### 6.2 DA-VPT implementation

Project uses raw deep prompts as class proxies, Query projection from frozen
attention, post-MHSA patch/CLS samples, Proxy-Anchor-like loss, epoch-wise class
representation update, `M=5`, default `beta=lambda=.05` and `ml_pool=tokens`.

Important paper mismatch:

- paper B32, warm-up10, 100 epochs; project B8/no corresponding warm-up/30;
- paper CE and mainly prompt+head; project focal/ordinal + adapters + prompt + head;
- paper main regime `M<<C`; project `M=C=5`, identity mapping;
- paper recommends extra unguided prompts for few-class tasks; project lacks them;
- paper tunes guidance layer and weights per backbone/task.

Exact diagnosis and refs are in
`DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md`.

### 6.3 Context generator

```text
bus patches
 → attention/mean pool to one dp vector
 → per-layer Linear ctx→M×dp
 → add per-layer P_base
 → shared/private up dp→D
 → concat prompts before MHSA
```

Context variants:

- prebus/densebus: current/prior pre history according to code path;
- postbus: post history only up to `l-1` because current post does not exist yet;
- dualbus gated: scalar patient/layer gate over pre/post pooled vectors;
- share: reuse adapter up-projection;
- noshare: private Xavier up-projection.

Known structural issues:

1. dynamic delta is tiny relative static anchor in checkpoints;
2. `P_base` duplicates Linear bias (`cos≈0.999999`);
3. dual gate stays about 0.5;
4. shared/noshare also differ initialization and cold-start;
5. zero prompt embeddings do not guarantee identical attention softmax;
6. generator recycles bus already injected by adapter;
7. one 16-D pooled context serves all prompts and dynamic rank ≤16;
8. postbus is stale and pre/post latent bases are not aligned explicitly.

---

## 7. Losses, heads, metrics and checkpoint policy

### 7.1 Loss formulations

Baseline focal: gamma 1.2. Baseline/common external implementation consumes
probabilities; v4 internal implementation consumes logits. Keep code path fixed
within ablation.

Ordinal CE:

\[
L=CE(z,y)+E_{p(k|x)}[(k-y)^2].
\]

Distance coefficient is 1.0 fixed. This is cost-sensitive softmax, not CORAL or
CORN.

Focal ordinal:

\[
L=L_{focal}+\lambda E[(k-y)^2].
\]

Tested `lambda=.1,.25` on ViT-B; neither won. On native 3DINO concat W24,
ordinal-CE slightly improved Accuracy but reduced QWK; on weighted W24 it hurt
Accuracy substantially.

CORAL/CORN were launched and abandoned at E28 by user because validation
Accuracy was poor. They have no valid test conclusion.

### 7.2 Metrics

- Accuracy: exact class hit;
- QWK: quadratic penalty for ordinal distance;
- macro OvR AUC: ranking quality averaged five classes;
- macro F1, MAE, off-by-one, per-class recall, ECE where available.

Kappa can exceed Accuracy numerically; they have different scales/definitions.
High QWK with lower Accuracy means many errors are adjacent rather than far.

### 7.3 Current live-table caveat

Updater evaluates both `best_acc.pt` and `best_kappa.pt`, then records whichever
has higher **test Accuracy**. Metrics in a row remain from one checkpoint, but
the choice used test labels. This is optimistic exploratory selection.

For final paper:

1. predeclare primary validation metric;
2. select exactly one checkpoint by validation;
3. evaluate test once;
4. repeat final methods across ≥3 seeds and report mean±SD/CI;
5. use paired seed-wise deltas for ablations.

---

## 8. Results snapshot

Full table: `HUNGPH_LIVE_RESULTS.md` and `.csv`. Key results:

### 8.1 Baselines

| Model | Acc | QWK | AUC | Note |
|---|---:|---:|---:|---|
| DenseNet121 | 67.91 | 84.02 | 89.92 | best overall table |
| MobileNetV2 | 66.14 | 81.91 | 88.88 | strong compact full FT |
| ResNet18 | 65.95 | 81.17 | 88.47 | full FT |
| ConvPass | 65.22 | 79.15 | 88.67 | PEFT baseline |
| DenseTransformer-v3 | 66.14 | 82.80 | 88.77 | canonical PEFT control |
| EViKO-v3 old | 64.55 | 81.54 | 88.52 | historical old |

### 8.2 Bridge v3→v4

| Stage | Acc | QWK | Interpretation |
|---|---:|---:|---|
| v3 canonical | 66.14 | 82.80 | anchor |
| B1 bus pre-dropout | 65.46 | 81.30 | hurt |
| B2 activation v4 | 63.94 | 81.43 | hurt |
| B3 multiscale | 64.98 | 78.54 | QWK hurt strongly |
| B4 patch-only bus | 65.59 | 80.98 | partial recovery |
| B5 single down | 65.95 | 80.80 | near Acc anchor, lower QWK |
| B6 weighted sum | 65.22 | 81.25 | no gain |
| B7 dropout .1 | 63.75 | 80.27 | hurt |
| B8 inflation mean | 65.04 | 81.01 | no gain |

The combined v4 package is harmful relative v3, but no individual row proves
3DINO is harmful.

### 8.3 V3 targeted prompt/loss

| Variant | Acc | QWK | AUC |
|---|---:|---:|---:|
| current-source focal control | 64.61 | 82.38 | — |
| CE control | 65.10 | 81.71 | — |
| ordinal CE | 64.98 | 79.59 | 87.75 |
| focal+ordinal .1 | 65.40 | 79.33 | 88.08 |
| focal+ordinal .25 | 64.98 | 79.42 | 87.94 |
| DA-VPT | 63.94 | 81.35 | — |
| ordinal+DA-VPT | 64.49 | 81.65 | — |
| prebus noshare | 64.85 | 81.74 | 88.26 |

Some failed rows later produced partial artifacts/checkpoints but live updater
marks them failed; do not infer final score without auditing their logs.

### 8.4 Native 3DINO decision-4

| Run | Acc | QWK | AUC | Params |
|---|---:|---:|---:|---:|
| concat W24 + ordinal | 66.50 | 80.92 | 88.90 | 3.385M |
| weighted W24 + ordinal | 64.67 | 82.68 | 88.96 | 2.797M |
| weighted W24 + focal | **66.75** | 82.32 | **89.05** | **2.797M** |
| concat W12 + ordinal | 65.95 | **82.79** | 88.78 | 3.091M |

Paired conclusions:

- weighted focal beats weighted ordinal Accuracy by 2.08 pp, McNemar p=.0164;
- concat ordinal beats weighted ordinal Accuracy by 1.83 pp but loses QWK;
- C24 vs C12 ordinal Accuracy difference is not reliable; C12 QWK better;
- AUC range only 88.78–89.05, so operating point/calibration drives much of
  Accuracy/QWK divergence.

C24 ordinal resume E24–E30 yielded no new best; continuing past E23 did not fix
plateau.

### 8.5 V4 prompts/generator

| Variant | Acc | QWK |
|---|---:|---:|
| v4 dense 3DINO baseline | 66.14 | 82.17 |
| raw VPT | 64.91 | 82.13 |
| raw VPT + ML | 64.98 | 82.83 |
| prebus shared | 66.08 | 82.44 |
| prebus noshare | 65.46 | 81.57 |
| postbus shared | 63.51 | 78.54 |
| postbus noshare | 65.10 | 81.77 |
| dual noshare | 65.89 | 82.49 |
| dual shared | 65.10 | 81.68 |

Generator is not universally harmful; best prebus/dual is near baseline. But
none demonstrates robust gain, and context branch audit shows it is mostly
static.

---

## 9. Reproducibility status

Fresh controls:

```text
dual_a E1–E15 = dual_b E1–E15 = solo E1–E15
```

They match trajectory/output exactly under current protocol. This rules against
the simple claim that any two concurrent sessions inherently change results.

Remaining non-bit-exact risks:

- `torch.use_deterministic_algorithms(True)` not globally used;
- `CUBLAS_WORKSPACE_CONFIG` not set;
- BF16 reductions/SDPA/Conv3D may have nondeterministic paths;
- checkpoints omit Python/NumPy/Torch RNG, DataLoader sampler and worker RNG;
- changing NW changes TorchIO augment stream;
- two NW8 sessions oversubscribe 8-CPU quota;
- source/data/runtime overlay can drift across servers;
- resume creates a new DataLoader/RNG lifecycle.

Server20/hieupt access was lost; future comparison checklist:

1. GPU/MIG/cgroup/runtime versions;
2. CSV/NPZ manifest and pretrained hashes;
3. exact source hash/launcher;
4. NW/seed/BF16/deterministic flags;
5. first-batch indices/input hash/logits/loss/gradient;
6. fresh E1–E15 trajectory before full rerun.

---

## 10. Known mistakes and invalid experiments

1. Two early `v3_3dino_*` targeted runs actually used v4-core concat, not pure
   v3 backbone swap. Keep artifacts but mark invalid for backbone conclusion.
2. CORAL/CORN were stopped by user at E28; no valid test result.
3. Earlier queue launched v4 settings after evidence v4 hurt v3; some GPU time
   was spent on a wrong experimental target. Correct native-3DINO wrapper was
   later implemented and run.
4. Historical result docs sometimes use old hieupt paths, NW6/NW16, FP32,
   20GB MIG or old SOTA number. Do not copy settings from them blindly.
5. Resume is not continuous bit-exact training; do not compare it as if RNG
   state were restored.
6. Naive gradient accumulation is not equivalent for Proxy-Anchor because sum
   is inside log and class-positive set changes by microbatch.
7. Test-oracle checkpoint selection must not enter final scientific table.

---

## 11. Current interpretation and unresolved questions

### Evidence-backed

- v4 combined design does not beat canonical v3 on ImageNet ViT-B;
- native 3DINO itself is viable and approximately competitive;
- weighted/full + full-strength ordinal is a bad Accuracy combination;
- weighted DenseBus learned weights are nearly uniform;
- raw VPT causes some cost before ML;
- DA-VPT ML scale is too large under current implementation;
- current generator dynamic context is tiny and contains duplicated static
  parameterization;
- fresh concurrency/solo replicas can match exactly on hungph.

### Still hypotheses

- metric gradient damages adapters;
- patient mean-pool is better than token pool for MRI;
- class-balanced XBM fixes rare-class proxy learning;
- smaller `beta/lambda` makes DA-VPT beneficial;
- static VPT is enough and dynamic generator unnecessary;
- multi-query pooling or exact zero gate makes generator useful;
- weighted W remains uniform because zero initialization/symmetry rather than
  data genuinely preferring average;
- loss×dense interaction repeats across seeds.

---

## 12. Recommended next experiments when server access returns

Priority order, not a factorial:

### Gate A — scientific reporting

1. Define checkpoint rule by validation only.
2. Repeat W24-focal and C12-ordinal native 3DINO over at least 3 seeds.
3. Report mean±SD/CI, per-class recall, AUC, QWK, Accuracy, MAE and calibration.

### Gate B — DA-VPT causal attribution

1. Exact chosen backbone/adapter baseline.
2. Raw VPT without ML.
3. Same raw VPT + current ML, but log loss components/gradient norms.
4. Patient mean-pool + low weights + 10-epoch ML ramp.
5. Winner with adapter frozen or ML feature branch detached.
6. Only if missing positives remain limiting: class-balanced XBM queue 4/8
   patients per class.

Do not call the current setup exact DA-VPT reproduction. A true reproduction
reference should also approximate paper B32, warm-up10, 100 epochs, CE,
prompt+head-only and supplemental prompts for few classes.

### Gate C — generator

1. Static-only `P_base` baseline.
2. Remove `W_gen` bias, normalize ctx, unify share/noshare init.
3. Add explicit gate that makes initial attention effect exactly zero.
4. Verify dynamic/static norm ratio and gate entropy during training.
5. Only then test per-prompt/multi-query pooling and prebus; postbus/dual lower
   priority until basis alignment is addressed.

### Gate D — DenseBus

1. Repeat winner seeds.
2. Compare learned W with fixed uniform and adjacent/favor-adjacent init.
3. Log W entropy, gradient norm and layer-wise ablation.
4. Do not claim interpretable layer selection while W remains uniform.

---

## 13. Output and launcher map

Main root:

```text
output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/
```

Subtrees:

- `baselines/`: full FT and PEFT baselines;
- `bridge_v3_to_v4/`: B1–B8 controlled bridge;
- `v3_targeted_ablation/`: v3 losses/prompts and controls;
- `repro_concurrency/`: dual_a/dual_b/solo controls;
- `v3_backbone_swap/`: correct initial native-3DINO pair;
- `v3_3dino_decision4/`: final four decision runs;
- `parallel_v4/`, `eviko_v4/`, `imagenet_v4/`: v4/prompt runs;
- `ordinal_heads/`: abandoned CORAL/CORN;
- `davpt_decision/`: partial/planned DA-VPT decision artifacts.

Important launchers:

- `run_baselines.sh`;
- `run_v3_v4_bridge.sh`;
- `run_v3_targeted_ablation.sh`;
- `run_densetransformer_repro_concurrency.sh`;
- `run_v3legacy_3dino_pair.sh`;
- `run_v3legacy_3dino_decision4.sh`;
- `run_resume_dino_v3_c24_ordce.sh`;
- `run_davpt_decision.sh`;
- `run_hungph_parallel.sh` and historical queue scripts.

Update table:

```bash
python code/update_hungph_results.py
```

Tests:

```bash
PYTHONPATH=code /network-volume/hungph-data/mri_venv/bin/python \
  -m eviko_conv.tests.test_dense
```

---

## 14. Download bundle contract

The handoff bundle must contain:

```text
download/
  code/                         # source and launchers; no pretrained weights
  docs/                         # all markdown/PDF/design artifacts
  output/server_compare/hungph/
    protocol_bs8_amp_nw8_seed42/ # logs, JSON, CSV, plots, predictions
  MANIFEST.txt
  README_DOWNLOAD.md
```

Excluded weight/checkpoint extensions:

```text
*.pt *.pth *.ckpt *.bin *.safetensors
```

Also omit generated Python caches and notebook checkpoints from the portable
code copy. `.npz` prediction artifacts in output are kept because they are small
evaluation evidence, not MRI dataset or model weights.

The ZIP is intended for local analysis, not resuming training. Weight/checkpoint
files remain on server storage and must be re-associated when access returns.

---

## 15. Final cautions for the next analyst

- Do not infer causality from one seed or <1 pp differences.
- Do not compare a v4-core 3DINO run with v3 ViT-B and call it backbone effect.
- Do not choose checkpoint using test labels in a paper result.
- Do not treat QWK > Accuracy as impossible; metrics differ mathematically.
- Do not increase augmentation to solve missing labels; sampling/memory controls
  class coverage, augmentation controls image invariance.
- Do not call four accumulated B8 metric losses a global B32 loss.
- Do not call generator context-aware based only on architecture; measure its
  dynamic term and gate.
- Do not delete partial/invalid logs; they preserve provenance even when excluded
  from conclusions.
- Preserve source/data/pretrain hashes and runtime overlay for every future run.

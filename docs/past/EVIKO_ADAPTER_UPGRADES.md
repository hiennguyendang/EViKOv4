# EViKO v4 — Menu nâng cấp Adapter (từ research round Convpass & hậu duệ)

> Tổng hợp từ vòng deep-research (22 nguồn primary, ~90 claim, verify đối kháng). Mỗi mục = 1 dòng
> ablation chạy được. Map thẳng vào code hiện tại: `DenseConvAdapter` ([adapters.py:127](code/eviko_conv/adapters.py#L127)),
> `MultiScaleConv3d` ([adapters.py:69](code/eviko_conv/adapters.py#L69)), `DenseBus` ([dense.py:17](code/eviko_conv/dense.py#L17)).
> Cột **Δcode** = sửa ở đâu; **cost** = param thêm; **khó** = easy/med/hard.
>
> Nguyên tắc chọn: accuracy gần trần label-noise (~65.71%) → ưu tiên cái **rẻ, đẩy QWK, hoặc mạnh story
> (interpretability / "surpass full-FT" / param-efficiency)**. Ưu tiên method có code công khai.

## Bối cảnh Convpass gốc (để biết mình đang đứng đâu)
Convpass gốc (Jie & Deng, [arXiv:2207.07039](https://arxiv.org/abs/2207.07039)): bypass = **3 conv**
(1×1 down → **3×3** conv ở bottleneck h=8 → 1×1 up) song song **cả MHSA lẫn MLP**, có **scaling factor `s`
học được** (search trên {0.01,0.1,1,10,100}), token reshape về lưới không gian trước conv, **[cls] coi như
1 ảnh riêng**. ~0.33M param (<0.5%). VTAB-1K 76.6% > NOAH 75.5% > full-FT 68.9%. Điểm mạnh: inductive bias
conv bù cho MHSA, **đặc biệt lợi ở low-data** (đúng ca của bạn). Điểm yếu thừa nhận: conv kiểu ResNet dễ bị
lừa dưới domain-shift đối kháng; gain **khiêm tốn trên task chuyên biệt (y tế/vệ tinh)**.

**→ Hệ quả cho bạn:** bạn đã có 3 thứ Convpass KHÔNG có (multiscale-dilated reparam, CBAM, DenseBus).
Nhưng **thiếu 2 thứ Convpass CÓ mà bạn bỏ**: (i) **scaling factor `s` học được**, (ii) đặt adapter song song
cả 2 sublayer (bạn có pre/post — ok). Bổ sung (i) là quick-win #1 bên dưới.

---

## TIER 1 — DROP-IN EASY WINS (1 flag hoặc <20 dòng, chạy ngay)

> ✅ **ĐÃ IMPLEMENT (2026-07-09)** — mặc định = hành vi cũ, chỉ bật qua flag; lõi dense + 7 test không đổi.
> Đã thêm vào Stage 3 của [run.sh](code/run.sh) (nhóm `s3b_*`). Flag map:
>
> | Exp | Flag `python -m eviko_conv.train ...` |
> |---|---|
> | E1 scaling s | `--adapter_scale_learn` (hoặc `--adapter_scale 0.1`) |
> | E2 Mona LN input | `--adapter_in_ln` |
> | E3 ordinal loss | `--loss ordinal_ce` (head softmax; `RunConfig.ordinal_squared` chọn (k-y)²/\|k-y\|) |
> | E4 multi-kernel 3/5/7 | `--conv_mode multikernel` |
> | E5 factorized conv | `--conv_factorized` |
> | E6 placement | `--adapter_layers deep_half` \| `shallow_half` |
> | combo E1+E2+E3 | `--adapter_scale_learn --adapter_in_ln --loss ordinal_ce` |
>
> Code: [config.py](code/eviko_conv/config.py) (field mới), [adapters.py](code/eviko_conv/adapters.py)
> (`MultiScaleConv3d` mode/factorized, `DenseConvAdapter` scale+in_ln), [losses.py](code/eviko_conv/losses.py)
> (`ordinal_ce_loss`), [model.py](code/eviko_conv/model.py) (E6), thread qua [factory.py](code/eviko_conv/factory.py)/[train.py](code/eviko_conv/train.py)/[viz.py](code/eviko_conv/viz.py).


**E1. Scaling factor `s` học được mỗi adapter (Convpass).**
- Cơ chế: nhân output bypass bằng scalar học được `s` trước khi cộng residual; up zero-init + `s` cho phép
  điều tiết biên độ, ổn định ở low-data. Convpass search `s` ∈ {0.01…100}.
- Δcode: thêm `self.s = nn.Parameter(tensor(init))` trong `DenseConvAdapter.__init__`, nhân vào `up` ở
  [adapters.py:200-201](code/eviko_conv/adapters.py#L200). Ablation: s∈{0.1,1,10} hoặc học.
- Lợi/cost: ổn định + gain nhỏ / **+2 param/adapter** (~0). Khó: **easy**. [2207.07039]

**E2. Scaled-LayerNorm input optimization (Mona).**
- Cơ chế: trước down, thay `x` bằng `x̂ = s₁·LN(x) + s₂·x` (s₁,s₂ học được) để chỉnh phân phối input từ
  tầng frozen → gradient ổn định hơn. Mona coi đây là chìa khoá để adapter **vượt full-FT**.
- Δcode: chèn 1 LayerNorm + 2 scalar ngay đầu `DenseConvAdapter.forward` trước `down`.
- Lợi/cost: ổn định + gain / **~dim param** (nhỏ). Khó: **easy**. [Mona, [arXiv:2408.08345](https://arxiv.org/abs/2408.08345)]

**E3. Distance-weighted ordinal loss (penalty-matrix reweighted CE).**
- Cơ chế: reweight CE bằng ma trận phạt `W[i,m]` = phạt khi đoán grade i mà thật là m (phạt lệch xa nặng
  hơn). **Không đổi head/kiến trúc**, chỉ đổi loss. Trên KL-grade: **thắng CE cả accuracy lẫn MAE** ở mọi
  classifier; VGG-19 + loss này đạt acc ~69.6–70.4%, MAE ~0.36.
- Δcode: thêm `loss_type='ordinal_ce'` trong [losses.py:52](code/eviko_conv/losses.py#L52), 1 hàm ~10 dòng.
- Lợi/cost: **đẩy QWK/MAE trực tiếp** / 0 param. Khó: **easy**. Nên chạy trước cả CORN. [ScienceDirect S0895611118304956]

**E4. True multi-kernel depthwise (3/5/7) thay dilated (Mona style).**
- Cơ chế: Mona dùng 3 depthwise conv kernel **3×3,5×5,7×7** rồi average + 1×1 pointwise (multi-scale
  "multi-cognitive"). Bạn đang xấp xỉ bằng dilated d=1,2,3 (RF 3/5/7). Thử biến thể kernel thật vs dilated.
- Δcode: thêm mode cho `MultiScaleConv3d` (giữ reparam). **KHÔNG phá reparam k=7 hiện có** — thêm nhánh
  song song, không sửa lõi cũ.
- Lợi/cost: có thể +gain / +param theo kernel. Khó: **easy-med**. [Mona 2408.08345]

**E5. Factorized 3D conv (1×k×k ⊕ k×1×1) (Med-Adapter).**
- Cơ chế: tách conv k³ thành cascaded `1×k×k` (trong-lát) + `k×1×1` (liên-lát) → **giảm mạnh param** mà vẫn
  bắt tương quan liên-slice — rất hợp MRI sagittal anisotropic (depth 120 vs 160×160).
- Δcode: thêm option factorized trong `MultiScaleConv3d`.
- Lợi/cost: param↓ nhiều, hợp anisotropy / param **giảm**. Khó: **easy-med**. [Med-Adapter/Med-Tuning [arXiv:2304.10880](https://arxiv.org/abs/2304.10880)]

**E6. Đặt adapter ở tầng SÂU nhiều hơn tầng nông (placement ablation).**
- Cơ chế: ablation Med-Adapter cho thấy nhét adapter chỉ ở tầng **đầu** làm giảm hiệu năng — tầng sau đóng
  góp nhiều hơn khi transfer weight pretrain. Thử: bật adapter chỉ ở nửa sau các block.
- Δcode: mask `use_adapter` theo layer_idx trong [model.py:88](code/eviko_conv/model.py#L88) forward.
- Lợi/cost: có thể +gain, param↓ / giảm. Khó: **easy**. [Med-Tuning 2304.10880]

---

## TIER 2 — MEDIUM STRUCTURAL (sửa module, ~50–150 dòng)

**M1. ARC: chia sẻ down/up giữa các tầng + hệ số re-compose (thay/bổ sung DenseBus).**
- Cơ chế: dùng CHUNG ma trận down & up cho mọi layer, mỗi layer chỉ học vector hệ số thấp chiều để
  "re-compose" → adapter layer-adaptive nhưng **param cực ít**. Đây là hướng cross-layer *tham số* khác
  DenseBus (vốn fuse *feature*). Ablation đối chứng đẹp: DenseBus (fuse feature) vs ARC (share weight).
- Δcode: biến thể `DenseBranch` với shared down/up + per-layer coeff. Không đụng lõi `DenseBus`.
- Lợi/cost: param↓ mạnh, story mới / giảm. Khó: **med**. [ARC [arXiv:2310.01843](https://arxiv.org/abs/2310.01843)]

**M2. Sparse Tuning / Inter-FI: fuse multi-level feature từ tầng nông (củng cố DenseBus).**
- Cơ chế: Sparse Tuning gắn **dense adapter tích hợp feature đa tầng từ các layer nông hơn**; Med-Adapter
  "Inter-FI" fuse bottleneck tầng hiện tại với output tầng trước bằng align+concat. **Đây là prior-art của
  chính DenseBus** → dùng để (a) định vị đóng góp: DenseBus = bản *học trọng số W + prune* của ý này, (b)
  làm baseline "concat cố định" (bạn đã có `dense_mix=concat`) so với W học được.
- Δcode: chủ yếu là **framing + ablation** (concat vs weighted_sum bạn đã có). Có thể thêm "fuse từ output
  tầng trước" (không chỉ bottleneck).
- Lợi/cost: **mạnh story interpretability** / ~0. Khó: **easy-med**. [Sparse Tuning [arXiv:2311.15010](https://arxiv.org/abs/2311.15010); Med-Tuning 2304.10880]

**M3. RepAdapter-style: gộp adapter vào trọng số khi infer (mở rộng reparam).**
- Cơ chế: RepAdapter dùng structural reparameterization để **merge adapter vào backbone → 0 chi phí infer**
  (+7.2% avg VTAB-1K, tiết kiệm tới 94.6% storage). Bạn đã reparam `MultiScaleConv3d` k=7; đẩy tiếp: gộp
  cả down/up (tuyến tính) khi deploy.
- Δcode: mở rộng `reparameterize()` cho phần Linear. Backbone frozen nên không merge vào backbone được,
  nhưng merge trong adapter vẫn giảm chi phí.
- Lợi/cost: story efficiency / 0 thêm. Khó: **med**. [RepAdapter [arXiv:2302.08106](https://arxiv.org/abs/2302.08106)]

**M4. LoRA trên Q,V của MHSA frozen — song song bypass conv (hybrid tuning).**
- Cơ chế: thêm LoRA rank thấp (r=4) vào projection Q/V của attention frozen, **bổ trợ** nhánh conv. MeLo
  cho thấy LoRA trên ViT y tế đạt ≥ full-FT ở ~0.17% param. Hybrid conv-bypass + LoRA-attn = 2 inductive
  bias khác nhau.
- Δcode: wrap Q/V trong backbone bằng LoRA (không unfreeze backbone). ~depth·2·r·dim param.
- Lợi/cost: +gain tiềm năng / nhỏ. Khó: **med**. [MeLo]; hợp với finding "ensemble adapter khác bias thắng đơn lẻ" [2402.02242].

**M5. Ensemble nhiều loại adapter (finding hệ thống).**
- Cơ chế: các PEFT khác inductive bias **mắc lỗi khác nhau & tự tin ở mẫu khác nhau** → ensemble (vd
  conv-bypass + LoRA + SSF) cho gain vượt bất kỳ cái đơn lẻ. Rẻ nếu chỉ ensemble ở inference.
- Δcode: train vài biến thể (đã có), ensemble logits ở eval (viz.py cộng logits).
- Lợi/cost: +gain ổn / 0 train thêm nếu tái dùng run cũ. Khó: **easy-med**. [PEFT benchmark [arXiv:2402.02242](https://arxiv.org/abs/2402.02242)]

---

## TIER 3 — AMBITIOUS REDESIGN (đổi chất adapter, story lớn)

**A1. Tri-plane / orthogonal-axis global path song song conv 3D (TP-Mamba).**
- Cơ chế: bên cạnh nhánh conv 3D **local**, thêm nhánh **global** flatten 3 mặt trực giao (axial HW,
  coronal DH, sagittal DW) xử lý bằng Mamba SSM (hoặc axial-attention) rồi fuse. Bắt ngữ cảnh dài trên MRI
  anisotropic mà conv local bỏ lỡ. TP-Mamba đạt 0.880 Dice trên ACDC cardiac MRI khi cắm vào SAM frozen.
- Δcode: thêm `TriPlaneBranch` song song `MultiScaleConv3d` trong adapter; fuse trước up.
- Lợi/cost: **novelty mạnh + hợp anisotropy** / +param vừa. Khó: **hard**. [TP-Mamba]

**A2. Frequency-gated conv (MFGC): tách cấu trúc vs chi tiết bằng 3D DCT.**
- Cơ chế: thay/bổ sung nhánh multiscale bằng khối **Multi-Frequency Gated Conv**: 3D DCT → thống kê kênh
  theo tần số (avg/max/min pool) → sigmoid gating reweight thành phần tần số → iDCT. Tách low-freq (cấu
  trúc xương) khỏi high-freq (biên/gai xương) — rất khớp dấu hiệu KL (gai xương, hẹp khe).
- Δcode: `FreqGatedConv3d` thay nhánh trong `MultiScaleConv3d` (giữ reparam nhánh cũ để ablate).
- Lợi/cost: novelty + có thể +QWK / +param vừa. Khó: **hard**. [TP-Mamba/MFGC]

**A3. Adapter quantize cực thấp (1-bit) — story efficiency/redundancy.**
- Cơ chế: adapter hội tụ ở **flat minima, kháng nhiễu** → quantize xuống **1-bit** gần như không mất
  accuracy, vượt các PET method ở storage nhỏ nhất. Thêm 1 claim "adapter của chúng tôi nén được".
- Δcode: post-train quantize adapter weights (không cần train lại). Thí nghiệm phụ.
- Lợi/cost: story param-efficiency / 0. Khó: **med**. [1-bit adapter [arXiv:2307.16867](https://arxiv.org/abs/2307.16867)]

**A4. FSEFT-style few-shot protocol trên 3D foundation model (validation armor).**
- Cơ chế: FSEFT = PEFT few-shot cho model segmentation 3D frozen (Swin-UNETR), có `bb3DAdapter`
  model-agnostic qua nhiều foundation model 3D. Không đổi adapter của bạn, mà đổi **giao thức eval**:
  báo cáo few-shot (k=1,5,10 mỗi lớp) → đánh trục "validation mỏng" từng bị reject.
- Δcode: subsample train theo k-shot trong [data.py](code/eviko_conv/data.py). Nhiều run rẻ.
- Lợi/cost: **đánh trục reject validation** / 0. Khó: **easy-med**. [FSEFT (jusiro/fewshot-finetuning)]

---

## Thứ tự chạy đề xuất (nhiều thí nghiệm, rẻ trước)
1. **E3 (ordinal loss)** + **E1 (scaling s)** + **E2 (Mona LN)** — 3 quick-win, khả năng đẩy QWK/ổn định, gần 0 param.
2. **E5/E4 (factorized / multi-kernel conv)** + **E6 (placement)** — tinh chỉnh nhánh conv cho anisotropy.
3. **M2 (framing DenseBus vs concat prior-art)** + **M1 (ARC đối chứng)** — củng cố + định vị đóng góp.
4. **M4/M5 (LoRA hybrid + ensemble)** — nếu cần đẩy số.
5. **A4 (few-shot protocol)** — rẻ, đánh trục reject; **A1/A2** nếu muốn novelty kiến trúc lớn.

## Cảnh báo phương pháp (từ chính research)
- **Tuning > kiến trúc:** benchmark cho thấy khi tune kỹ hyperparam, nhiều PEFT (kể cả bias-only) **ngang
  nhau** trên VTAB-1K. ⇒ mọi so sánh adapter phải **tune công bằng `s`, lr, wd** — nếu không, "gain" là ảo.
  [2402.02242]
- **Gain trên task y tế/chuyên biệt vốn khiêm tốn** (Convpass tự thừa nhận) ⇒ đừng kỳ vọng nhảy vọt
  accuracy; nhắm QWK/MAE/calibration + story.
- CORN > CORAL (bỏ ràng buộc weight-sharing, linh hoạt hơn) — nếu dùng ordinal head thì ưu tiên CORN
  (bạn đã wire). [CORN [arXiv:2111.08851](https://arxiv.org/abs/2111.08851)]

*(Nguồn: vòng deep-research 2026-07-09; danh sách URL đầy đủ trong journal của workflow. Một số claim mới
verify một phần — kiểm lại paper gốc trước khi trích số vào bản thảo.)*

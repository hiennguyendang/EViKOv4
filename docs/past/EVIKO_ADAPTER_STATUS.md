# EViKO v4 — Trạng thái Adapter Upgrades + Hướng research mới (2024–2026)

> **Mục đích:** (Phần 1) chốt rõ upgrade nào **ĐÃ LÀM / CHƯA LÀM** trong menu `EVIKO_ADAPTER_UPGRADES.md`,
> đối chiếu trực tiếp với code `code/eviko_conv/`. (Phần 2) danh sách kỹ thuật adapter **mới 2024–2026**
> đáng thử, kể cả hướng **đập-đi-xây-lại** (không bắt buộc giữ Convpass/DenseBus).
>
> Audit code: 2026-07-09. Mốc so mọi run = **QWK/acc 65.71%** (trần label-noise ~0.81 QWK).
> Nguyên tắc: KHÔNG chạy đua accuracy tuyệt đối → nhắm **QWK/MAE/calibration + story (đóng góp có kiểm
> soát / interpretability / param-efficiency)**.

---

## PHẦN 1 — AUDIT: ĐÃ LÀM vs CHƯA LÀM

### 1.1 Tier-1 (drop-in) — ✅ ĐÃ LÀM TOÀN BỘ

Mọi upgrade Tier-1 đều đã code + wire vào CLI flag, **mặc định = hành vi cũ** (chỉ bật qua flag → lõi dense
+ 7 unit-test không đổi). Xác nhận từ code:

| Exp | Cơ chế | Flag | Vị trí code (đã verify) | Trạng thái |
|---|---|---|---|---|
| **E1** | scaling factor `s` học được (Convpass) | `--adapter_scale 0.1` / `--adapter_scale_learn` | `config.py:43-44`; `adapters.py:185-190` (param/buffer) + `:246` (`up*self.scale`) | ✅ |
| **E2** | Mona scaled-LayerNorm input `x̂=s₁·LN(x)+s₂·x` | `--adapter_in_ln` | `config.py:45`; `adapters.py:191-196` + forward `:219-221` | ✅ |
| **E3** | distance-weighted ordinal loss `CE + Σ Pₖ(k−y)²` | `--loss ordinal_ce` | `losses.py:52-66` (`ordinal_ce_loss`) + `build_criterion:78-80` | ✅ |
| **E4** | conv multi-kernel thật 3/5/7 (Mona) | `--conv_mode multikernel` | `config.py:41`; `adapters.py:82-83,95` | ✅ |
| **E5** | factorized conv `1×k×k ⊕ k×1×1` (Med-Adapter) | `--conv_factorized` | `config.py:42`; `adapters.py:86-92` | ✅ |
| **E6** | đặt adapter chỉ nửa tầng sâu (Med-Adapter) | `--adapter_layers deep_half` \| `shallow_half` | `model.py:40-47` (`_adapter_active`) + forward `:110` | ✅ |

**⚠️ Lưu ý kỹ thuật (E4/E5):** biến thể `multikernel`/`factorized` **KHÔNG reparameterize** được — `MultiScaleConv3d.reparameterize()`
bỏ qua cấu hình phi-chuẩn (`adapters.py:124-125`). Chỉ nhánh mặc định (3× k=3 dilated) mới gập thành k=7.
→ E4/E5 **đắt hơn khi inference**. Không sai, chỉ cần biết khi so param/tốc độ.

### 1.2 Hạ tầng thí nghiệm — ✅ ĐÃ LÀM

| Tính năng | Flag | Vị trí | Trạng thái |
|---|---|---|---|
| **Linear probe** (frozen backbone + head, bỏ adapter) — mẫu số của Δ(DenseBus) | `--no_adapter` | `model.py:39,65-70,110` (`use_adapter=False`) | ✅ |
| **CORN ordinal head** + corn_loss | `--head corn --loss corn` | `heads.py:45` (`build_head`); `losses.py:34-49` (`corn_loss`) | ✅ (wired) |
| **Ablation DenseBus** `none/adjacent/full`, `weighted_sum/concat`, `W_init` | `--dense_mode --dense_mix --dense_W_init` | `config.py:30-32`; `train.py:31-33` | ✅ |
| AdamW (khi wd>0) + head dropout + chọn ckpt theo QWK | `--weight_decay --head_dropout --early_stop_metric kappa` | `train.py:54-58` | ✅ |
| Expose hyperparam | `--pool --seed --lr --max_lr --dp` | `train.py:34-57` | ✅ |
| Viz + eval (confusion, ECE, **W-heatmap**, predictions.csv) | `python -m eviko_conv.viz` | `viz.py` | ✅ |
| Pipeline chạy tuần tự Stage 0–6 | `bash run.sh [stages]` | `run.sh` | ✅ |

### 1.3 Tier-2 (structural) — ❌ CHƯA LÀM (backlog), trừ hạ tầng lẻ

| Exp | Cơ chế | Trạng thái | Ghi chú |
|---|---|---|---|
| **M1** | ARC: share down/up + per-layer re-compose coeff | ❌ chưa | đối chứng "share weight" vs DenseBus "fuse feature" |
| **M2** | Inter-FI framing (DenseBus = prior-art có W học + prune) | 🟡 **một phần** | `DenseBus.get_weight_matrix()`+`apply_sparsify()` **đã có** (`dense.py:60,68,144,147`); `dense_mix=concat` (baseline cố định) **đã có**. **CHƯA:** `apply_sparsify` chưa expose thành CLI flag trong `train.py`; framing/thí nghiệm chưa viết |
| **M3** | RepAdapter: merge adapter vào trọng số khi infer | 🟡 **một phần** | conv reparam k=7 **đã có** (`adapters.py:116-145`). **CHƯA:** merge down/up tuyến tính; **bị chặn** bởi phi-tuyến (QuickGELU + CBAM) → không nuốt trọn được như RepAdapter |
| **M4** | LoRA trên Q/V của MHSA frozen (hybrid) | ❌ chưa | wrap qkv bằng LoRA rank thấp |
| **M5** | ensemble adapter khác inductive bias (eval-time) | ❌ chưa | cộng logits ở `viz.py` |

### 1.4 Tier-3 (redesign) — ❌ CHƯA LÀM (backlog)

| Exp | Cơ chế | Trạng thái |
|---|---|---|
| **A1** | tri-plane / Mamba global path song song conv 3D | ❌ chưa |
| **A2** | frequency-gated conv (3D-DCT/FFT tách cấu trúc vs chi tiết) | ❌ chưa |
| **A3** | 1-bit adapter quantize (story efficiency) | ❌ chưa |
| **A4** | few-shot protocol (k-shot, đánh trục "validation mỏng") | ❌ chưa |

### 1.5 Tóm tắt 1 dòng
> **ĐÃ XONG:** toàn bộ Tier-1 (E1–E6) + linear-probe + CORN + ablation DenseBus + viz + run.sh.
> **DỞ DANG:** M2 (có prune+concat, thiếu framing/flag), M3 (có conv-reparam, thiếu merge tuyến tính).
> **CHƯA ĐỘNG:** M1, M4, M5, A1–A4.
> → Việc **cần chạy tiếp trước tiên** không phải code thêm, mà **chạy `run.sh 0 1 3`** để lấy Δ(DenseBus)
> và xem E1–E6 nào đẩy QWK. Chỉ code Tier-2/3 sau khi biết nhánh nào đáng.

---

## PHẦN 2 — HƯỚNG RESEARCH MỚI 2024–2026

> Nguồn: deep-research 2026-07-09 (workflow `wr269qmzs`) — 6 góc, 28 nguồn primary, 128 claim trích.
> Bước verify đối kháng + synthesis bị cắt giữa chừng do session-limit → **mức độ tin cậy đánh dấu rõ**:
> - **✅✅** = đã qua 3-vote adversarial verify (confirm).
> - **✅** = trích thẳng từ paper gốc (có quote) nhưng CHƯA verify đối kháng (limit) — vẫn đáng tin vì là chữ trong paper.
> - **⚠️** = claim bị bác một phần hoặc chưa kiểm được → đọc kỹ.
>
> **Kim chỉ nam đọc phần này:** ta KHÔNG chạy đua accuracy (đã chạm trần ~0.81 QWK). Ưu tiên theo thứ tự:
> (1) đẩy **QWK/MAE/calibration**, (2) **story** đóng-góp-có-kiểm-soát / interpretability / param-efficiency,
> (3) hướng kiến trúc mới đáng **đập-đi-xây-lại**. Cảnh báo xuyên suốt (✅✅ có bằng chứng): **"tuning > kiến
> trúc"** — với tune công bằng, đa số PEFT method cho kết quả *tương đương* ([2409.16434]); nên mọi "gain
> kiến trúc" phải chứng minh trên baseline đã tune kỹ, nếu không là ảo.

### ⭐ SHORTLIST — nếu chỉ thử 4 thứ (xếp theo ROI cho EViKO)

| # | Hướng | Paper | Vì sao ưu tiên | Loại |
|---|---|---|---|---|
| **1** | **Soft-label unimodal cho KL** | [2605.28176] | Đánh THẲNG vào label-noise ceiling; báo cáo **QWK 0.777 vs 0.616 one-hot** (~+0.16) trên chính KL-grade; **0 param, đổi target thôi**. | drop-in |
| **2** | **ORCU — ordinal loss unimodal + calibrated** | [2410.15658] | Drop-in LOSS, ép **unimodality + calibration** đồng thời — khớp mục tiêu QWK/ECE của bạn; tương thích frozen-ViT+adapter. | drop-in |
| **3** | **Attentive multi-layer fusion** | [2601.09322] | **Prior-art gần DenseBus nhất** → vừa để *định vị đóng góp*, vừa là baseline mạnh để so; gain ổn định trên 20 dataset. | drop-in / framing |
| **4** | **CDA-Mamba MFGC (frequency-gated 3D)** | CDA-Mamba 2025 | Hiện thực hóa **A2** của bạn: 3D-DCT tách & gate băng tần — hợp dấu hiệu KL (gai xương=high-freq). | redesign nhánh |

> Ba cái đầu là **drop-in rẻ, đúng trục "không chạy đua accuracy"** → làm trước. Cái #4 là nhánh redesign
> có paper hậu thuẫn.

---

### 2.1 PEFT / adapter thị giác mới (ngoài Convpass/Mona/RepAdapter)

- **Mona** — [2408.08345] (CVPR 2025). ✅✅ Xác nhận: 3 DWConv 3/5/7 average + scaled-LN input `s₁·LN(x)+s₂·x`.
  → **Bạn đã port (E2,E4).** Không mới với bạn nữa; giữ làm mốc.
- **Adapter-X** — [2406.03051] (CVPR 2025). ✅ PEFT đầu tiên vượt full-FT trên **cả 2D image lẫn 3D**; lõi =
  **sparse mixture-of-adapters + shared params động**. ⚠️ *"3D" của họ là **point-cloud** (1.88% param), KHÔNG
  phải voxel MRI* → hiệu quả **không chuyển thẳng** sang volumetric. *Fit: trung bình. Redesign.*
- **Fair PEFT benchmark** — [2409.16434]. ✅✅ *"Với implement + tune công bằng, đa số PEFT method (VPT,
  Adapter, Adaptformer, Convpass, RepAdapter, BitFit, LoRA, SSF, FacT…) cho kết quả tương đương."* → **Đây là
  lá chắn phương pháp**: mọi ablation của bạn phải tune công bằng `s`/lr/wd. *Fit: bắt buộc đọc.*
- **RepAdapter reparam** — [2402.02242]. ✅✅ merge adapter → 0 chi phí infer (bạn đã biết; M3, bị chặn bởi
  phi-tuyến).

### 2.2 PEFT 3D y tế trên foundation model đóng băng ⭐ (nhóm sát EViKO nhất)

- **AnyMC3D — "Revisiting 2D Foundation Models for Scalable 3D Medical Classification"** — [2512.12887]
  (12/2025). ✅✅ *general-purpose FM (DINOv3 frozen) + ~1M plugin/task **có thể SÁNH** medical-specific FM trên
  phân loại 3D.* ⚠️ **Claim mạnh hơn "vượt native-3D" bị BÁC (vote 1-2)** → đừng trích câu đó. *Fit: cao —
  đúng paradigm "frozen 2D→3D + plugin nhẹ" của bạn. Drop-in tư tưởng.*
- **Bio2Vol (CSDHA)** — MICCAI 2025 (paper 1852). ✅(chưa verify) Module **Cross-slice Dual-head Attention**
  fuse liên-lát bằng cách **tái dùng attention head 2D frozen — 0 param mới** (khác ST-Adapter/AIM cắm module).
  *Fit: cao & lạ — story "param-efficiency tuyệt đối". Redesign nhánh inter-slice.*
- **LoRA-3D-conv** — [2511.06163] (ISBI 2026). ✅✅ LoRA cho **kernel conv 3D** qua factorize low-rank 2D;
  **1.64M param, ít hơn 113×**, acc 71.9%/AUC 0.716. *Fit: cao nếu đổi sang backbone conv 3D. Drop-in cho conv-FM.*
- **PEMMA** — [2504.13645] (2025). ✅ LoRA **+ DoRA** trên attention của UNETR/Swin-UNETR frozen; multi-modal,
  **8% param** sánh early-fusion. *Fit: khá — nếu muốn thêm nhánh LoRA-on-QV (M4 của bạn). Drop-in.*
- **TP-Mamba** — MICCAI 2024 (`xmed-lab/TP-Mamba`). ✅ adapter **tri-plane Mamba** cắm vào **SAM frozen** cho seg
  3D = **đúng setting adapter-trên-frozen-VFM**; lõi = mixture 3D-depthwise-conv + Mamba dọc 3 mặt phẳng. *Fit:
  cao — mẫu redesign trực tiếp (xem 2.4).*

### 2.3 Ordinal + robust label-noise ⭐ (đánh thẳng trần dataset)

- **Soft-labelling KL/knee-OA** — [2605.28176] (2026). ✅(chưa verify) Thay one-hot bằng **phân phối soft unimodal**
  (binomial/beta/triangular/exponential) tâm tại grade; **beta đạt QWK 0.777 vs 0.616 one-hot** (~+0.16) cùng
  backbone. Mã hóa cả *ordinal proximity* lẫn *inter-observer uncertainty*. **0 param.** *Fit: RẤT cao — #1
  shortlist. Drop-in.*
- **ORCU** — [2410.15658] (OpenReview 2025). ✅(chưa verify) **Loss drop-in**: soft ordinal encoding +
  **log-barrier ordinal-aware** → ép **unimodality + calibration** đồng thời; SOTA calibration trên 4 benchmark
  ordinal *không* mất accuracy. *Fit: RẤT cao — #2 shortlist. Drop-in (thay/thêm cạnh `ordinal_ce` E3).*
- **ORDAC** — [2509.02351] (2025). ✅(chưa verify) **Sửa nhãn thích ứng** (mỗi nhãn = Gaussian mean+std, hiệu
  chỉnh qua K-fold) thay vì lọc mẫu — data-centric, hợp low-data + label-noise ceiling. *Fit: cao. Trung bình
  (cần vòng K-fold).*
- **Dual-head hierarchical supervision** — [2605.00718] (2026). ✅(chưa verify) Thêm **head phụ nhị phân "có OA
  hay không"** cạnh head KL trên encoder 3D chung → trên **OAIZIB-CM knee-MRI**: KL macro-AUC **+0.12**, acc
  **+0.21**, F1 **+0.21** (ResNet3D). ⚠️ **Backbone-dependent**: mạnh cho ResNet3D, *null/âm* cho nnMamba. *Fit:
  cao (là knee-MRI + ordinal), nhưng phải test trên chính backbone bạn. Drop-in head phụ.*
- **Siamese progression + noise slope** — [2503.10440] (MICCAI 2025). ✅(chưa verify) Học **γ=2^α per-pair** re-weight
  loss để chiết khấu mẫu mờ/nhiễu; antisymmetric logit equivariance cho dự đoán từ cặp ảnh. *Fit: trung bình
  (thiết kế cho progression theo cặp — bạn là single-scan). Redesign.*

### 2.4 State-space / Mamba / frequency — hướng ĐẬP-ĐI-XÂY-LẠI

- **CDA-Mamba — Multi-Frequency Gated Convolution (MFGC)** — 2025. ✅(chưa verify) Dùng **3D-DCT** trích đặc
  trưng theo **nhiều băng tần** rồi **gate động** trộn với đặc trưng không gian. → **Hiện thực chính xác ý A2**
  của bạn (frequency-gated conv). *Fit: cao cho KL (cấu trúc xương=low-freq, gai/khe hẹp=high-freq). Redesign
  nhánh conv.*
- **Mamba-Adaptor** — [2505.12685] (2025). ✅(chưa verify) Adapter cho vision-Mamba: **Adaptor-T** (chọn vị trí
  "memory" học được, chống quên hidden-state) + **Adaptor-S** (**multi-scale dilated depthwise conv** bơm
  inductive bias không gian). ⚠️ *Adaptor-S ≈ đúng `MultiScaleConv3d` của bạn* → gợi ý: nếu chuyển backbone
  sang Mamba, conv-branch của bạn tái dùng được gần như nguyên. *Fit: cao nếu redesign sang Mamba.*
- **MambaPEFT** — [2411.03855] (ICLR 2025). ✅(chưa verify) Benchmark 20 biến thể PEFT cho Mamba; kết luận đáng
  chú ý: **PEFT hiệu quả cho Mamba HƠN cho Transformer**. → nếu Mamba là backbone, PEFT của bạn có thể lời hơn.
  *Fit: tham chiếu chiến lược. Redesign.*
- **TP-Mamba** (đã nêu 2.2). Mẫu redesign: **giữ frozen-VFM + thay DenseConvAdapter bằng tri-plane-Mamba
  adapter**. Rủi ro: Mamba 3D chưa có pretrain domain-knee → mất lợi thế frozen.

### 2.5 Foundation model / SSL knee-MRI (backbone thay thế) — cẩn trọng

- **SSL trên hospital knee-OA** — [2603.24903]. ✅(chưa verify) *Image-only SSL cải thiện linear-probe **nhưng
  KHÔNG vượt ImageNet khi full-FT**; đổ lỗi corpus mismatch (chỉ bệnh nhân đã có OA).* → **Bằng chứng ủng hộ
  kết luận nội bộ của bạn**: đổi/pretrain encoder khó dịch trần. *Fit: trích làm luận cứ, đừng kỳ vọng.*
- **Supervised DL > frozen-FM embedding** — Springer [10.1007/s10278-025-01636-x] (2025). ✅(chưa verify)
  ResNet18/ConvNeXt **thắng** embedding của BiomedCLIP/RAD-DINO (frozen→XGBoost) trên KL grading. ⚠️ **Cảnh báo:
  frozen-FM KHÔNG phải liều thuốc tiên** cho knee-OA. *Fit: đọc để chỉnh kỳ vọng.*
- **OAI-DINO** (ISMRM 2025 #4014), **OrthoFoundation** ([2601.18250], DINOv2 trên 1.2M ảnh knee X-ray+MRI),
  **OrthoDiffusion** ([2602.20752], 3 diffusion 3D theo hướng, 15,948 knee-MRI), **SS-FewSOME** ([2407.09515],
  few-shot SSL ~30 ảnh khỏe, Spearman 0.43). ✅(chưa verify) — các **backbone/SSL domain-knee** ứng viên nếu
  muốn đổi encoder. *Fit: tuỳ — chỉ đáng nếu weight công khai + license OK; nhớ trần dataset.*

### 2.6 Cross-layer fusion — prior-art để ĐỊNH VỊ DenseBus ⭐

- **"Beyond the Final Layer: Attentive Multi-Layer Fusion for ViT"** — [2601.09322] (2026). ✅(chưa verify)
  Học **trọng số attention gộp token-feature qua MỌI tầng ViT** thay vì chỉ tầng cuối; gain ổn định > linear-probe
  trên 20 dataset. → **Đây là prior-art GẦN DenseBus NHẤT.** *Hệ quả cho bạn: (a) phải cite + đối chứng để
  DenseBus không bị gọi trùng; (b) điểm phân biệt của bạn = DenseBus có **softmax-W + prune + diễn giải** và fuse
  **bottleneck-adapter** (không chỉ token). Dùng làm baseline mạnh trong Stage 3.*
- **Multi-Layer Visual Feature Fusion in MLLMs** — CVPR 2025 (Lin et al). ✅(chưa verify) Fuse feature **khác
  stage** giúp; thêm feature **cùng stage** thì lợi ích giảm/âm. → *Ủng hộ thiết kế DenseBus chỉ đáng khi các
  tầng bổ sung nhau* (giải thích tại sao `none<adjacent<full` có thể KHÔNG đơn điệu — nếu tầng gần nhau dư thừa).
- **Adapter placement** — [2410.15858] (vị trí adapter phụ thuộc task, đặt đều mọi block là dưới tối ưu) +
  [2602.04019] (**tầng giữa** thường thắng shallow-only/deep-only). ✅(chưa verify) → **Tinh chỉnh E6**: thử
  `middle_half` chứ không chỉ `deep_half`.

---

### 2.7 Bản đồ ánh xạ vào code EViKO

| Hướng mới | Map vào | Việc code | Ưu tiên |
|---|---|---|---|
| Soft-label unimodal [2605.28176] | loss/target mới (cạnh E3) | thêm `--loss soft_unimodal` + hàm sinh soft target | **P0** (rẻ, đánh trần) |
| ORCU loss [2410.15658] | `losses.py` | thêm `ordinal_unimodal_calib` | **P0** |
| Attentive multi-layer fusion [2601.09322] | đối chứng DenseBus | baseline riêng trong `run.sh` Stage 3 + cite | **P1** (framing) |
| Dual-head OA phụ [2605.00718] | `heads.py` | head nhị phân aux + loss cộng | **P1** |
| CDA-Mamba MFGC (A2) | `MultiScaleConv3d` → thêm nhánh freq | `FreqGatedConv3d` (3D-DCT) | **P2** (redesign nhánh) |
| middle-layer placement [2602.04019] | E6 | thêm choice `middle_half` | **P2** (rẻ) |
| LoRA-QV / DoRA (PEMMA) | M4 | wrap qkv frozen bằng LoRA | **P2** |
| Tri-plane-Mamba adapter (TP-Mamba) | thay DenseConvAdapter | redesign lớn | **P3** (chỉ nếu P0–P2 hết đường) |

> **Kết luận chiến lược:** đừng đập-đi-xây-lại vội. Bốn thứ đáng làm **ngay** đều **rẻ và drop-in** (soft-label,
> ORCU, attentive-fusion baseline, dual-head) — chúng đánh đúng trục "QWK/calibration + framing" mà không cần bỏ
> Convpass/DenseBus. Redesign (Mamba/frequency) chỉ nên khi (a) đã tune công bằng theo [2409.16434] mà Δ vẫn yếu,
> **và** (b) có bằng chứng nhánh mới thắng trên chính data KL của bạn. Nhớ: **trần ~0.81 QWK là của dataset**, mọi
> hướng ở đây nhắm QWK/MAE/calibration/story — không hứa nhảy accuracy.

*(Ghi chú tin cậy: 9 claim ✅✅ đã 3-vote; phần còn lại ✅ trích từ paper gốc nhưng verify đối kháng bị cắt do
session-limit 2026-07-09 18:20 ICT. Trước khi trích số vào bài báo, đọc lại paper gốc xác nhận con số.)*

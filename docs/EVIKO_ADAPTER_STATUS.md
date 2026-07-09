# EViKO v4 — Trạng thái Adapter Upgrades + Hướng research mới (2024–2026)

> **Mục đích:** (Phần 1) chốt rõ upgrade nào **ĐÃ LÀM / CHƯA LÀM** trong menu `EVIKO_ADAPTER_UPGRADES.md`,
> đối chiếu trực tiếp với code `code/eviko_conv/`. (Phần 2) danh sách kỹ thuật adapter **mới 2024–2026**
> đáng thử, kể cả hướng **đập-đi-xây-lại** (không bắt buộc giữ ConvPass/DenseBus).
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
| **E1** | scaling factor `s` học được (ConvPass) | `--adapter_scale 0.1` / `--adapter_scale_learn` | `config.py:43-44`; `adapters.py:185-190` (param/buffer) + `:246` (`up*self.scale`) | ✅ |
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

> ⏳ *Đang chạy deep-research (workflow `wr269qmzs`, 2026-07-09). Phần này sẽ được điền bằng danh sách paper
> cụ thể (arXiv ID/venue) + đánh giá fit cho setting "ordinal 3D-MRI trên frozen ViT, low-data, đã chạm trần".
> Cấu trúc dự kiến: (2.1) PEFT/adapter mới ngoài ConvPass/Mona/RepAdapter; (2.2) PEFT 3D y tế; (2.3) ordinal
> + label-noise robust; (2.4) Mamba/frequency/tri-plane redesign; (2.5) foundation model knee-MRI; (2.6)
> cross-layer fusion prior-art cho DenseBus. Mỗi mục: ý tưởng 1–2 câu · vì sao hợp/không · chi phí · drop-in
> hay redesign.*

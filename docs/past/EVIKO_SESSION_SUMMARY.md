# EViKO v4 — TỔNG HỢP PHIÊN (điểm vào duy nhất)

> **Đọc file này trước.** Nó gói toàn bộ những gì đã làm + cách chạy thí nghiệm. Chi tiết nằm ở các doc
> con được link bên dưới. Cây thư mục đã tổ chức lại: **code = `evk/`** (trước là `code/`), **doc = `docs/`**.

---

## 0. TL;DR (đọc trong 30 giây)

- **Vấn đề:** đổi encoder sang 3DINO ViT-L nhưng kết quả (acc 65.10 / QWK 0.8112) **không vượt** mốc SOTA
  nội bộ **65.71%**. → Đúng như dự đoán: swap encoder không dịch được trần (~0.81 QWK là **trần
  label-noise của dataset**, nhiều kiến trúc cùng chạm).
- **Việc cần làm KHÔNG phải** đẩy accuracy tuyệt đối, mà **chứng minh DenseBus đóng góp có kiểm soát**
  (đánh vào lý do reject cũ: "marginal-gain / grab-bag / validation mỏng").
- **Đã dựng xong hạ tầng thí nghiệm:** linear-probe baseline, ablation DenseBus, 6 nâng cấp adapter
  (Tier-1 từ research Convpass & hậu duệ), pipeline eval + visualize (W-heatmap), và **`evk/run.sh`
  chạy tất cả tuần tự**.
- **Bước tiếp theo của bạn:** `cd evk && bash run.sh 0 1 3` → gửi lại log + bảng SUMMARY để phân tích.

---

## 1. Bối cảnh & chẩn đoán

**Bài toán:** phân loại KL-grade (0–4, ordinal) từ knee-MRI 3D, PEFT trên **ViT frozen** (chỉ train ~1%
param). Metric chính **QWK**, phụ acc/MAE/off-by-one.

**Mốc tham chiếu (đã đính chính):** SOTA nội bộ = **accuracy 65.71%**. Các số cũ trong paper (65.95…)
**SAI, bỏ**. Xem banner đầu [HISTORY.md](HISTORY.md).

**Chẩn đoán vì sao 3DINO không cải thiện** (từ [log.txt](log.txt), chi tiết trong lịch sử phiên):
1. **Trần dataset**, không phải trần encoder — ViT-B/ImageNet, DenseNet-121, ViT-L/3DINO đều hội tụ ~0.81 QWK.
2. **Overfit rõ:** train acc leo 42→76%, val kẹt ~65%, val-loss chạm đáy E16 rồi tăng. Optimizer cũ là
   Adam **không weight-decay**, head không dropout.
3. **Thiếu con số quan trọng nhất:** linear-probe của 3DINO frozen (không adapter) → chưa biết DenseBus
   đóng góp thật bao nhiêu.
4. **Chọn checkpoint theo accuracy** trong khi metric là QWK (bỏ lỡ QWK 0.8148 @E21).
5. Lợi thế domain của 3DINO bị "phẫu thuật" resize kernel/pos-embed bào mòn.

---

## 2. Đã bàn giao trong phiên (map tới file)

### 2a. Sửa số liệu
- [HISTORY.md](HISTORY.md): banner đính chính **SOTA = 65.71%** + 2 chỗ số cũ.

### 2b. Code mới (trong `evk/eviko_conv/`) — KHÔNG đụng lõi dense (`config/adapters/dense` + 7 test giữ nguyên hành vi mặc định)
| Tính năng | Flag | File |
|---|---|---|
| **Linear probe** (backbone frozen + head, bỏ adapter) — baseline "sàn" encoder | `--no_adapter` | `model.py`, `factory.py` |
| **AdamW** khi có weight-decay + **dropout head** | `--weight_decay 0.05 --head_dropout 0.1` | `engine.py`, `heads.py` |
| Chọn checkpoint theo **QWK** | `--early_stop_metric kappa` | `run_config.py` |
| Expose hyperparam | `--pool --seed --lr --max_lr --dense_W_init` | `train.py` |
| **Visualize + eval** (confusion, reliability/ECE, **W-heatmap**, predictions.csv, test_metrics.json) | `python -m eviko_conv.viz --out_dir <run>` | `viz.py` |
| Lưu `meta.json` + `test_metrics.json` mỗi run | (tự động) | `train.py` |

### 2c. Nâng cấp Adapter — Tier-1 (từ vòng deep-research Convpass & hậu duệ)
Mỗi cái = 1 flag, **mặc định = hành vi cũ**. Chi tiết + Tier-2/3 (backlog) ở [EVIKO_ADAPTER_UPGRADES.md](EVIKO_ADAPTER_UPGRADES.md).

| Exp | Cơ chế (1 dòng) | Flag |
|---|---|---|
| **E1** | scaling factor `s` học được (Convpass — bạn đang thiếu) | `--adapter_scale_learn` |
| **E2** | Mona scaled-LayerNorm input `x̂=s₁·LN(x)+s₂·x` | `--adapter_in_ln` |
| **E3** | ordinal loss: CE + Σ Pₖ·(k−y)² (phạt lệch xa, khớp QWK) | `--loss ordinal_ce` |
| **E4** | conv multi-kernel thật 3/5/7 (Mona) thay dilated | `--conv_mode multikernel` |
| **E5** | factorized conv 1×k×k ⊕ k×1×1 (hợp MRI anisotropic) | `--conv_factorized` |
| **E6** | đặt adapter chỉ ở nửa tầng sâu | `--adapter_layers deep_half` |

### 2d. Docs & memory
- [EVIKO_V4_TESTPLAN.md](EVIKO_V4_TESTPLAN.md) — lộ trình Stage 0–6.
- [EVIKO_ADAPTER_UPGRADES.md](EVIKO_ADAPTER_UPGRADES.md) — menu 15 thí nghiệm (Tier 1 đã code, Tier 2/3 backlog).
- Memory: `eviko-sota-baseline`, `eviko-v4-testplan`, `eviko-adapter-upgrades`.

---

## 3. ⭐ `evk/run.sh` — MỤC ĐÍCH & CÁCH DÙNG

### 3.1 Mục đích
Một script **chạy tuần tự toàn bộ ma trận thí nghiệm** (Stage 0→6), mỗi thí nghiệm vào **thư mục riêng**,
tự **eval + visualize**, rồi **in bảng tổng** so với mốc 65.71%. Thiết kế để:
- **Resume-safe:** thí nghiệm nào đã có `test_metrics.json` thì **SKIP** (không train lại). Chạy lại an toàn.
- **So sánh công bằng:** mọi dòng dùng chung seed/epochs/lr → khác biệt là do biến ablation, không do nhiễu.
- **Một biến mỗi dòng:** mỗi run = baseline + đúng 1 thay đổi → đọc được Δ.

### 3.2 Trước khi chạy — sửa 1 lần
Mở [`evk/run.sh`](../evk/run.sh), phần `# ---------- CHỈNH ĐƯỜNG DẪN Ở ĐÂY ----------` (đầu file):
```bash
DINO_CKPT=".../3dino_vit_weights.pth"     # checkpoint 3DINO
VITB_CKPT=".../vit_base_..._in21k.pth"    # ViT-B ImageNet (cho baseline backbone-agnostic)
VITL_CKPT=".../vit_large_..._in21k.pth"   # (tùy chọn, chỉ Stage 6)
CSV=".../unified_xray_mri_label.csv"
DATA_ROOT=".../MRI_Numpy/"
ROOT=".../output/eviko_v4_runs"           # nơi chứa MỌI kết quả
EPOCHS=30
```
Env server (script tự export sẵn `PROTOCOL_BUFFERS...` + `PYTORCH_CUDA_ALLOC_CONF`); **`numpy<2` phải cài
sẵn**. Batch-size tự chọn theo backbone (ViT-L/3DINO → 4, base → 8).

### 3.3 Chạy
```bash
cd evk
bash run.sh 0        # 1 stage
bash run.sh 0 1 3    # nhiều stage (cách nhau bởi dấu cách)
bash run.sh          # TẤT CẢ stage 0..6
```

### 3.4 Các Stage làm gì
| Stage | Nội dung | Vì sao |
|---|---|---|
| **0** | chạy 7 unit-test lõi dense | **BẮT BUỘC chạy trước** — xác nhận thêm flag không làm vỡ lõi |
| **1** ⭐ | linear-probe (3DINO cls/mean, ViT-B) | **baseline "sàn" — con số quan trọng nhất**, mẫu số của Δ |
| **2** | v4 full hiện tại (chọn checkpoint theo QWK) | mốc so cho ablation |
| **3** ⭐ | ablation DenseBus (`none/adjacent/full`, `mix`, `dp`, `W_init`) **+ nhóm Tier-1** (`s3b_*`: E1–E6 + combo) | bằng chứng đóng góp + thử nâng cấp adapter |
| **4** | chống overfit (`weight_decay`, `head_dropout`) | nhích trần val 1–2 điểm |
| **5** | CORN ordinal head/loss | khớp QWK |
| **6** | backbone-agnostic (ViT-L: linear-probe vs +DenseBus) | validation + lá chắn pháp lý |

> Nhóm **Tier-1 (`s3b_*`) chạy cùng Stage 3** (`bash run.sh 3`): mỗi `s3b_*` = baseline `full` + đúng 1
> nâng cấp adapter, cộng `s3b_combo` = E1+E2+E3.

### 3.5 Kết quả ở đâu
Mỗi run → `ROOT/<tên_run>/` chứa:
- `best.pt` (checkpoint tốt nhất theo QWK)
- `test_metrics.json` (acc/QWK/MAE/off1 + per-class + confusion) · `meta.json` (để dựng lại model)
- `confusion_matrix.png` · `reliability.png` (ECE) · **`dense_W_pre.png` / `dense_W_post.png`** (heatmap W —
  diễn giải cốt lõi) · `predictions.csv`

Cuối script in **bảng SUMMARY**: mỗi run 1 dòng (backbone, LP=linear-probe/DB=DenseBus, acc/QWK/MAE/off1/ECE),
đánh dấu `<` nếu acc ≥ 65.71%. **Cách đọc:** so **Δ = (DB) − (LP)** cùng backbone; nếu `none<adjacent<full`
đơn điệu → DenseBus đóng góp thật.

### 3.6 Vá lỗi nhanh
- **Thiếu weights ViT-L** (Stage 6): bỏ qua stage đó hoặc điền `VITL_CKPT`.
- **OOM trên MIG 20GB:** giảm `--train_bs` (sửa hàm `bs_for` trong script) hoặc thêm gradient-checkpointing (backlog).
- **Chạy lại 1 run:** xoá thư mục `ROOT/<tên_run>/` rồi chạy lại stage tương ứng (SKIP dựa trên `test_metrics.json`).
- **Visualize lại 1 run có sẵn:** `python -m eviko_conv.viz --out_dir ROOT/<tên_run> --csv_path ... --data_root ...`

---

## 4. Bước tiếp theo
1. `cd evk && bash run.sh 0 1 3` (test lõi → sàn encoder → ablation + Tier-1).
2. Gửi lại **log + bảng SUMMARY**.
3. Phân tích sẽ trả lời: (a) Δ(DenseBus) có thật không, (b) Tier-1 nào đẩy QWK, (c) vòng thí nghiệm kế
   (Tier-2/3 hoặc bỏ nhánh yếu). Nếu Δ yếu → xoay story sang interpretability/ordinal, **không** ép số bằng đổi encoder.

## 5. Ràng buộc đang giữ
- **Không** train hộ (bạn tự chạy server). **Không** phá lõi dense (`config/adapters/dense` + test) — mọi
  nâng cấp là tùy chọn mặc-định-tắt.
- Backbone-agnostic ≥3 backbone (vừa validation vừa lá chắn pháp lý 3DINO: CC-BY-NC-ND + patent).

*(Lưu ý: link nội bộ trong vài doc con vẫn ghi `code/…` — nay là `evk/…` sau khi đổi tên thư mục; nội dung không đổi.)*

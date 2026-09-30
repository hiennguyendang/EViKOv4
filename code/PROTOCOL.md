# PROTOCOL — cấu hình CHÍNH THỨC cho toàn bộ run (baseline + EViKO v4)

Các số VRAM ở §2 được đo trên slice 2g.20gb trước đây. Môi trường hiện tại ngày
2026-07-27 là **H100 80GB, MIG 3g.40gb**, **quota 8 CPU** (`cpu.max=800000/100000`);
`nproc=128` chỉ là view/cpuset của host. Cấu hình model/train vẫn giữ nguyên.

---

## 1. Cấu hình chốt

| tham số | giá trị | ghi chú |
|---|---|---|
| **batch size** | **8 (thật, mọi model)** | không còn dùng grad_accum ở đâu cả — xem §2 |
| precision | **bfloat16 (AMP)** cho TẤT CẢ | đồng nhất baseline và v4 |
| num_workers (train) | **8** | val/test = 4 |
| seed | **42** | |
| epochs / patience | 30 / 10 | early stop chỉ được phép từ epoch 25 trở đi |
| optimizer | Adam lr=1e-4 | AdamW nếu weight_decay>0 |
| scheduler | OneCycleLR max_lr=3e-4, pct_start=0.2, div=10, final_div=1000, cos | step theo **optimizer-step** |
| loss | Focal(gamma=1.2) | |
| early_stop_metric | **accuracy** | advisor yêu cầu acc là chỉ số chính; vẫn lưu best_kappa |
| task | 5 lớp KL 0–4 (`--mode ordinal`) | `ordinal` = **cách gộp nhãn**, KHÔNG phải ordinal loss |
| test AUC | macro OvR ROC-AUC, 5 lớp | tính từ probability của đúng checkpoint được báo cáo |

### batch cụ thể từng nhóm
| nhóm | train_bs | grad_accum | AMP | VRAM đo được |
|---|--:|--:|---|--:|
| densenet121, mobilenetv2 (BatchNorm) | 8 | 1 | **có** | 14.80 / 12.77 GB |
| resnet18, efficientnet-b0 (BatchNorm) | 8 | 1 | **có** | 6.45 / 2.64 GB |
| ViT-B, PEFT (LayerNorm) | 8 | 1 | **có** | 12.90 GB |
| **EViKO v4 / 3dino (LayerNorm)** | **8** | **1** | **có** | 8.03 GB |

**Không còn grad accumulation ở bất kỳ đâu.** Mọi model đều thấy batch thật 8 mẫu.

Quy tắc early stop dùng số epoch bắt đầu từ 1: chỉ dừng khi đồng thời
`completed_epoch >= 25` và `epochs_since_best >= patience` (mặc định
`patience=10`). Mỗi best mới theo validation metric đã chọn đặt bộ đếm stale về
0. Vì vậy best ở E9 làm patience đủ tại E19 nhưng run vẫn phải qua E25 nếu
không có best mới; best ở E22 reset patience và với horizon 30 thì run đi hết
E30 (10 epoch stale tiếp theo chỉ đủ ở E32).

Trước đây v4 phải chạy `4 × accum 2` vì 3dino OOM ở bs=8. Sau khi đổi Attention sang
`F.scaled_dot_product_attention` (§2) thì bs=8 chỉ tốn 8.03 GB, nên accumulation trở nên
không cần thiết — và đó là điều **may mắn**, vì với các run `--use_ml` thì accumulation
vốn KHÔNG hợp lệ (§3c).

---

## 2. VRAM đo được — và vì sao giờ bs=8 chạy được cho mọi thứ

Trần slice = 21.1 GB. `peak reserved` đo bằng `torch.cuda.max_memory_reserved()`:

| model | bs=4 FP32 | bs=8 FP32 | bs=8 BF16 |
|---|--:|--:|--:|
| efficientnet-b0 | 2.06 | 4.06 ✓ | 2.64 ✓ |
| resnet18 | 6.22 | 12.25 ✓ | 6.45 ✓ |
| mobilenetv2 | 12.35 | **OOM** | 12.77 ✓ |
| densenet121 | 14.31 | **OOM** | 14.80 ✓ |
| ViT-B | ~9 | 16.49 ✓ | 12.90 ✓ |
| **3dino (ViT-L)** — attention cũ | **11.90** | **OOM** | **OOM** |
| **3dino (ViT-L)** — sau khi dùng SDPA | **4.89** | — | **8.03** ✓ |

3dino (attention cũ) thêm: bs=6 FP32 = 17.23 ✓, bs=6 BF16 = **OOM**, bs=4 BF16 = 13.55.

### Vì sao 3dino từng OOM — và cách sửa

Thủ phạm KHÔNG phải conv adapter (đã kiểm: model có 217 `Conv3d`, 48 `DenseConvAdapter`,
48 `MultiScaleConv3d` nhưng **0 BatchNorm, 0 InstanceNorm, 0 buffer `running_*`**, chỉ 49
`LayerNorm` — conv áp dụng độc lập từng mẫu nên không phụ thuộc batch).

Thủ phạm là `Attention.forward` tự nhân ma trận rồi softmax, tức vật chất hoá tensor
`(B, heads, N, N)`. Với **N≈1001, heads=16, depth=24**, riêng nó đã ~12 GB ở bs=4 —
gần như toàn bộ VRAM của model. `F.scaled_dot_product_attention` không bao giờ dựng
tensor đó (flash / mem-efficient kernel).

Thay thế là **tương đương toán học**: không dropout, không mask, `scale` mặc định của SDPA
đúng bằng `head_dim**-0.5`. Kiểm chứng ở float64: forward lệch `2.2e-16`, gradient lệch `7.8e-16`.

---

## 3. Ba điều phản trực giác (đã kiểm chứng, đừng "sửa" lại)

**(a) Với 3dino, AMP làm TỐN THÊM VRAM** — 13.55 GB (BF16) vs 11.90 GB (FP32) ở bs=4.
Nguyên nhân: 3dino có **309M param nhưng chỉ 2.77M trainable** (backbone đóng băng); autocast phải
giữ thêm bản sao bf16 của toàn bộ trọng số (~0.6 GB) + buffer ép kiểu, lớn hơn phần activation
tiết kiệm được. Với baseline (model nhỏ, train toàn bộ) thì AMP cắt gần nửa.

→ **VẪN BẬT AMP cho 3dino.** 13.55 GB còn cách trần 21.1 GB rất xa, nên phần tốn thêm
không gây hậu quả gì; đồng nhất precision giữa baseline và v4 quan trọng hơn.
(Bản trước của file này kết luận "không bật AMP cho 3dino" — SAI: đã lấy một quan sát
về VRAM để suy ra quyết định protocol, trong khi VRAM không hề là ràng buộc ở bs=4.
AMP chỉ đáng bỏ nếu nó gây OOM hoặc ép giảm batch, và ở đây nó không làm cả hai.)

**(b) Lỗi `NVML_SUCCESS == r INTERNAL ASSERT FAILED ... CUDACachingAllocator.cpp:844` = OOM.**
Khi cấp phát thất bại, PyTorch gọi NVML để dựng chuỗi "CUDA out of memory"; NVML bị MIG chặn quyền
nên assert nổ **thay cho** thông báo OOM. Gặp lỗi này → giảm batch, đừng đi tìm bug NVML.

**(c) Với `--use_ml`, grad accumulation KHÔNG hợp lệ.** `proxy_anchor_loss`
(`ext/vpt.py`) tính `cos = P @ X.T` trên **toàn batch** rồi
`log1p( Σ_batch exp(...) )` — tổng nằm **bên trong log** nên không tách được theo
micro-batch. Thêm nữa hệ số chuẩn hoá `n_wp = with_pos.sum()` phụ thuộc **những lớp có
mặt trong batch**.

Đo trực tiếp (batch 8 lệch lớp giống KL thật, chia 2 micro-batch 4):

| | giá trị |
|---|--:|
| loss bs=8 nguyên khối | 11.797 |
| loss bs=4 × accum 2 | 9.554 |
| lệch loss | **19%** |
| lệch gradient max | **2.34e-01** |
| cosine giữa 2 gradient | **0.918** |

Lớp có mặt: bs=8 thấy `[0,1,2,3,4]`, còn hai micro-batch chỉ thấy `[0,1]` và `[2,3,4]`.
Với lệch lớp thật (KL_4 ~3%), micro-batch 4 mẫu **gần như không bao giờ chứa KL_4** →
proxy của lớp đó không có positive để học.

→ **Run có `--use_ml` bắt buộc dùng batch THẬT, không accumulation.** Con số
"tương đương 2.98e-08" chỉ đúng cho model không có `--use_ml`; đừng trích nó cho mọi run.

---

## 4. Bằng chứng AMP không hại (resnet18, bs=8, 2 epoch)

| | test acc | test QWK | NaN |
|---|--:|--:|---|
| FP32 | 53.30% | 0.6031 | – |
| **BF16** | **53.36%** | 0.6106 | **0** |

Dùng **bfloat16** (không phải float16): dải mũ bằng FP32 → **không cần GradScaler**, gần như loại
rủi ro NaN. Engine có chốt `isfinite` sẽ dừng ngay nếu loss ra NaN/Inf.

**Giới hạn của bằng chứng này:** chỉ 2 epoch — đủ loại trừ hỏng nặng, CHƯA đủ để tuyên bố
"AMP ngang FP32" ở mức 30 epoch. Muốn chắc: chạy resnet18 đủ 30 epoch cả hai chế độ rồi so.

---

## 5. Reproducibility — cấu hình giống nhau là điều kiện cần, chưa đủ

1. **env** — dựng từ `baselines/requirements.txt` (Python 3.10.12, torch 2.3.1+cu121, cuDNN 8.9.2)
2. **seed** = 42
3. **num_workers** — augment torchio chạy trong worker, mỗi worker có luồng RNG riêng
   (`base_seed + worker_id`), batch chia round-robin → **đổi NW = đổi dữ liệu augment = đổi kết quả**.
   Đo được: đổi NW 4→8 làm test acc lệch **2.87%**, trong khi đổi FP32→BF16 chỉ lệch **0.06%**.
   → **num_workers là "hạt giống thứ hai", phải cố định.**
4. **batch size** = 8 (thật, không accumulation)
5. **precision** — theo bảng §1, không trộn tuỳ tiện
6. **execution concurrency** — số session đồng thời cũng phải được ghi lại. DataLoader đã seed
   độc lập, nhưng concurrent GPU execution/CPU oversubscription vẫn đang được kiểm bằng control
   `dual_a`, `dual_b`, `solo` ở cùng checkpoint E15. Mọi replica được so theo epoch với
   anchor `baselines/densetransformer`, vốn chạy liên tục E1–E27 trong điều kiện có session kèm.
7. **cùng H100 MIG** — slice 20/40GB cùng kiến trúc Hopper; khác dung lượng/tốc độ không đủ để
   mặc định giải thích lệch accuracy, nhưng vẫn phải ghi rõ loại slice khi đối chiếu.

Ngoài các trường trên, run cuối phải có source/data/pretrain SHA256, environment lock thật,
strict-determinism diagnostic và so trajectory/hash theo step. Kết luận khoa học phải được xác
nhận qua nhiều seed. Checklist và decision tree đầy đủ nằm tại
`docs/now/REPRODUCIBILITY_AND_DAVPT_BATCH.md`.

---

## 6. Khác biệt còn tồn tại giữa hai codebase (ghi để minh bạch)

- **FocalLoss**: `baselines/` dùng package ngoài `focal_loss` nhận **xác suất**
  (`FocalLoss(gamma)(softmax(logits), y)`); `eviko_conv/` dùng bản tự viết nhận **logits**
  (tự `log_softmax`). Tương đương về toán, bản của eviko_conv ổn định số học hơn.
- `--mode ordinal` = giữ 5 lớp KL, **không** phải ordinal loss. Ordinal loss thật
  (`--loss ordinal_ce`, `--head corn`) chỉ có ở v4 và **chỉ dùng làm ablation**, KHÔNG đưa vào baseline.

---

## 7. Cảnh báo vận hành

- Trên slice 20GB, không chạy hai model lớn nếu tổng peak vượt trần. Slice hiện tại là 40GB và
  đang chạy hai session có chủ đích; vẫn phải kiểm tổng peak trước khi ghép cặp.
- Trước khi launch, kiểm tra chỉ có **1 master**: nhiều master sót từ lần trước đã từng gây
  2 run chạy song song.
- Trên slice 40GB có thể chạy **2 session**, nhưng quota hiện chỉ 8 CPU. Hai run NW8 đồng thời
  yêu cầu 16 train workers nên oversubscribe CPU; đây là lý do phải có control dual-vs-solo.
- AMP **không làm nhanh hơn** ở đây (1375s → 1355s): workload nghẽn ở **CPU nạp/augment dữ liệu**,
  không phải GPU. Muốn nhanh phải gỡ nút thắt CPU.

---

## 8. Protocol checkpoint ngắn cho reproducibility

Phép thử tái lập không đổi `epochs` thành 15. Nó giữ `epochs=30` để OneCycleLR có đúng
horizon chính thức, rồi dùng `--stop_after_epoch 15` để dừng ngay sau khi đã lưu checkpoint
E15. Đây là control hạ tầng, không phải kết quả full-run để thay số 30 epoch trong bảng chính.

Macro AUC phải được tính trong mỗi lượt test. Bảng hiện tại chọn checkpoint có test Accuracy
cao hơn giữa `best_acc.pt` và `best_kappa.pt`, nên AUC trên cùng hàng bắt buộc lấy từ chính
checkpoint đó. Đây là exploratory/oracle selection; báo cáo paper cuối phải chốt checkpoint
bằng validation trước khi nhìn test.

Phép thử resume lưu snapshot E15 của hai run concurrent, resume cả hai tới E20, rồi so
trajectory E1–E20 của từng run với anchor DenseTransformer gốc. Anchor chạy liên tục 27 epoch
và log timestamp xác nhận có companion workload trong toàn bộ thời gian. Resume chỉ được coi
là nguyên nhân nếu replica khớp anchor đến E15 rồi lệch từ E16. DenseTransformer/common hiện
chỉ lưu model/optimizer/scheduler, không lưu global RNG, sampler-generator hoặc worker RNG.

---

## 9. DA-VPT: physical batch và effective metric set

Không dùng gradient accumulation 4×8 để gọi là DA-VPT batch 32: tổng exponential nằm trong
log của Proxy-Anchor nên bốn loss riêng không bằng một loss global. Batch 8 hiện chỉ có khoảng
7.7% xác suất chứa đủ năm KL grade; batch 32 cũng chỉ khoảng 60.4% vì KL4 chiếm 2.93%.

Hướng ưu tiên là giữ physical MRI batch 8 và dùng **class-balanced cross-batch memory** cho
mean-patch/CLS feature ở các guided layer, bắt đầu 8 entry mỗi class (40 patient history).
Queue phải train-only, detached, deterministic và được checkpoint đầy đủ. Đây không phải exact
batch 40; nếu cần exact virtual batch 32 thì dùng two-pass gradient cache, không dùng accumulation.
Thiết kế, công thức, memory estimate và ablation gate nằm trong
`docs/now/REPRODUCIBILITY_AND_DAVPT_BATCH.md`.

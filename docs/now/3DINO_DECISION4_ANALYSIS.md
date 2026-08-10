# Native 3DINO × v3-legacy decision-4 — kết quả và phân tích

> Chốt artifact: 2026-07-28 UTC. Protocol: seed 42, train/eval batch 8/4, BF16 AMP, NW8,
> 30 epochs, Adam + OneCycle, frozen native 3DINO ViT-L/24 blocks, v3-legacy adapters.
> Source of truth: `output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_3dino_decision4/`.

## 1. Kết quả được ghi vào bảng live

Bảng dưới tuân thủ rule exploratory hiện tại: giữa `best_acc.pt` và `best_kappa.pt`, lấy checkpoint có
**test Accuracy cao hơn**; mọi metric trên cùng hàng đến từ đúng checkpoint đó.

| run | dense/loss/window | checkpoint | Test Acc ↑ | Test QWK ↑ | Macro AUC ↑ | Macro F1 ↑ | MAE ↓ | Params |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `dino_v3_c24_ordce` | concat / ordinal-CE / W24 | best_acc | 66.50% | 80.92% | 88.90% | **63.52%** | 0.4101 | 3,385,429 |
| `dino_v3_w24_ordce` | weighted / ordinal-CE / W24 | best_acc (tie) | 64.67% | 82.68% | 88.96% | 60.61% | 0.4004 | **2,796,757** |
| `dino_v3_w24_focal` | weighted / focal / W24 | best_acc | **66.75%** | 82.32% | **89.05%** | 62.35% | **0.3930** | **2,796,757** |
| `dino_v3_c12_ordce` | concat / ordinal-CE / W12 | best_kappa | 65.95% | **82.79%** | 88.78% | 63.49% | **0.3930** | 3,090,517 |

Resource:

| run | checkpoint storage | peak allocated VRAM |
|---|---:|---:|
| C24 ordinal | 13.05 MB | 7.64 GB |
| W24 ordinal | **10.81 MB** | **7.36 GB** |
| W24 focal | **10.81 MB** | **7.36 GB** |
| C12 ordinal | 11.93 MB | 7.51 GB |

Theo rule Accuracy hiện tại, **W24-focal là winner thực dụng**: Accuracy/AUC cao nhất, MAE đồng thấp nhất,
và ít parameter/VRAM nhất trong bốn run. Chênh Accuracy với C24-ordinal chỉ 0.24 điểm phần trăm, nên không
được gọi là thắng chắc qua seed; lợi thế hiệu quả tài nguyên thì rõ.

## 2. Cả hai checkpoint — không được bỏ qua

| run/checkpoint | Acc | QWK | AUC | MAE | off-by-one |
|---|---:|---:|---:|---:|---:|
| C24-O / best_acc | **66.50%** | 80.92% | 88.90% | 0.4101 | 92.54% |
| C24-O / best_kappa | 66.32% | **83.41%** | **89.55%** | **0.3790** | **95.78%** |
| W24-O / best_acc | 64.67% | 82.68% | 88.96% | 0.4004 | 95.35% |
| W24-O / best_kappa | 64.67% | 82.68% | 88.96% | 0.4004 | 95.35% |
| W24-F / best_acc | **66.75%** | 82.32% | 89.05% | 0.3930 | 94.01% |
| W24-F / best_kappa | 65.95% | **82.54%** | **89.19%** | **0.3924** | **94.80%** |
| C12-O / best_acc | 65.53% | **82.86%** | **89.06%** | **0.3912** | **95.42%** |
| C12-O / best_kappa | **65.95%** | 82.79% | 88.78% | 0.3930 | 94.74% |

C24-O là cảnh báo lớn nhất: `best_kappa` chỉ kém `best_acc` đúng **3/1,636 test samples** về Accuracy,
nhưng hơn 2.50 điểm QWK, hơn 0.65 điểm AUC, giảm MAE 0.031 và tăng off-by-one 3.24 điểm. Vì rule hiện tại
oracle theo test Accuracy nên bảng chọn checkpoint có clinical/ordinal profile tệ hơn chỉ để lấy thêm ba mẫu.

Rule này hữu ích để khám phá nhưng **không hợp lệ cho báo cáo khoa học cuối**: checkpoint phải được chọn bằng
validation metric đã khai báo trước rồi test đúng một lần. Nếu primary metric là Accuracy thì dùng
validation-best-Accuracy; nếu mục tiêu ordinal/clinical thì cân nhắc validation QWK hoặc một composite được
chốt trước, không nhìn test để chọn.

## 3. Validation dynamics và phép thử resume

| run | best val Acc (epoch) | best val QWK (epoch) | trạng thái cuối |
|---|---:|---:|---|
| C24-O | 64.54% (E13) | 82.27% (E23) | dừng patience E23, rồi resume E24–E30 |
| W24-O | 65.52% (E21) | 81.25% (E21) | full E30 |
| W24-F | 66.87% (E21) | 81.79% (E30) | full E30 |
| C12-O | **67.24% (E29)** | **82.64% (E21)** | full E30 |

Resume C24-O **không cải thiện checkpoint**:

- E23: train Acc 71.78%, val Acc 64.29%, val QWK 82.27%;
- E24–E30: val Accuracy chỉ 62.70–64.05%, val QWK cao nhất 81.88%;
- E30: train Acc 76.13%, val Acc 63.31%, val QWK 81.65%.

Train tiếp tục tăng trong khi validation không tăng và val loss quay lên: đây là plateau/overfit, không phải
early stopping bỏ lỡ một Accuracy peak. Resume vẫn có giá trị vì đã kiểm chứng trực tiếp nghi ngờ đó. Lưu ý
resume phục hồi model/optimizer/scheduler/training state nhưng không phục hồi RNG/DataLoader worker state,
nên E24–E30 không bit-exact với một continuous E1–E30 run.

## 4. Ba paired contrasts đã định trước

### 4.1 Concat hay weighted khi cùng W24 + ordinal-CE?

`C24-O − W24-O`:

- Accuracy: **+1.83 pp** cho concat;
- QWK: **−1.76 pp** cho concat;
- AUC: −0.06 pp, gần như bằng nhau;
- Macro F1: +2.91 pp cho concat;
- concat tốn thêm 588,672 parameters (+21.0% so với weighted; weighted giảm 17.4% so với concat).

Trên 1,636 test samples, concat đúng/weighted sai 128 mẫu; weighted đúng/concat sai 98 mẫu; McNemar exact
`p=0.0535`. Paired bootstrap 95% CI của chênh Accuracy khoảng `[+0.06,+3.67]` pp, nhưng đây vẫn chỉ là một
seed và checkpoint được test-oracle chọn. Không có dominance: concat ưu tiên Accuracy/F1, weighted ưu tiên
QWK/efficiency.

### 4.2 Ordinal-CE hay focal khi cùng weighted W24?

`W24-F − W24-O`:

- Accuracy: **+2.08 pp** cho focal;
- QWK: −0.35 pp cho focal;
- AUC: +0.09 pp cho focal;
- Macro F1: +1.74 pp và MAE giảm 0.0073 cho focal.

Focal đúng/ordinal sai 112 mẫu; ordinal đúng/focal sai 78 mẫu; McNemar exact `p=0.0164`. Paired bootstrap
95% CI của gain Accuracy khoảng `[+0.43,+3.79]` pp. Đây là bằng chứng mạnh nhất trong decision-4 rằng
**full-strength ordinal-CE penalty hệ số 1.0 có hại cho Accuracy khi dùng weighted bus**. Nó chỉ mua khoảng
0.35 pp QWK, không đủ bù 2.08 pp Accuracy nếu Accuracy là primary.

### 4.3 Full 24-history hay cửa sổ 12 khi cùng concat + ordinal-CE?

`C24-O − C12-O`:

- Accuracy: +0.55 pp cho W24;
- QWK: **−1.87 pp** cho W24;
- AUC: +0.12 pp cho W24;
- C12 giảm 294,912 parameters (8.7%) và khoảng 0.14 GB peak allocation.

McNemar Accuracy `p=0.602`; bootstrap CI khoảng `[−1.41,+2.38]` pp: không có bằng chứng Accuracy đáng tin
rằng full history tốt hơn W12. QWK của C12 cao hơn; bootstrap chênh QWK C24−C12 khoảng
`[−3.17,−0.62]` pp trên fixed test set. **Không cần toàn bộ 24 buses** theo tín hiệu hiện tại; W12 là điểm
trade-off hợp lý hơn cho ordinal.

## 5. Hoàn thiện factorial bằng control C24-focal đã chạy trước

Run `v3_backbone_swap/v3legacy_3dino_focal` chính là ô C24-focal cùng protocol:

| dense mix | focal Acc/QWK/AUC | ordinal-CE Acc/QWK/AUC | ordinal effect trên Acc |
|---|---|---|---:|
| concat W24 | 65.95 / 82.17 / 89.05 | 66.50 / 80.92 / 88.90 | +0.55 pp |
| weighted W24 | **66.75 / 82.32 / 89.05** | 64.67 / 82.68 / 88.96 | **−2.08 pp** |

Vì ordinal effect đổi dấu giữa concat và weighted, có tương tác `loss × dense_mix`; difference-in-differences
Accuracy khoảng **2.63 pp**. Do đó không được kết luận “ordinal luôn có hại” từ W24-weighted, cũng không được
kết luận “ordinal có lợi” từ C24. Với concat, +0.55 pp Accuracy của ordinal so với focal không có ý nghĩa rõ
(McNemar `p=0.575`), và phải trả −1.25 pp QWK.

Weighted-focal so với concat-focal tăng 0.79 pp Accuracy và 0.15 pp QWK với ít parameter hơn, nhưng McNemar
`p=0.380`; coi đây là one-seed preference, chưa phải proof weighted thắng.

## 6. Hành vi theo KL grade

Recall của checkpoint được bảng chọn:

| run | KL0 | KL1 | KL2 | KL3 | KL4 |
|---|---:|---:|---:|---:|---:|
| C24-O | 89.31% | 20.27% | **62.73%** | 65.89% | **86.00%** |
| W24-O | 86.48% | 23.99% | 55.91% | **76.64%** | 54.00% |
| W24-F | **90.57%** | 22.64% | 58.64% | 74.77% | 62.00% |
| C12-O | 84.28% | **31.08%** | 58.86% | 72.90% | 72.00% |

Dataset support là `[636,296,440,214,50]`. Tất cả model vẫn nghiêng mạnh về KL0 và bỏ sót KL1; đây là
nút thắt chung, không riêng DA-VPT. C12-O cân bằng nhất: recall KL1 cao hơn 8–11 pp và KL4 72%, giải thích
QWK/macro-F1 tốt dù Accuracy không cao nhất. C24-O lấy Accuracy bằng KL0/KL2/KL4 rất cao nhưng KL1 chỉ 20%
và có nhiều lỗi xa hơn (MAE/off-by-one kém), nên QWK tụt mạnh ở checkpoint best_acc.

## 7. Kết luận quyết định

1. Nếu primary là **Accuracy + hiệu quả**, giữ `weighted_sum W24 + focal`: 66.75% Acc, 82.32% QWK,
   89.05% AUC, 2.80M trainable params.
2. Nếu primary là **ordinal robustness/cân bằng grade**, `concat W12 + ordinal-CE` đáng giữ làm nhánh phụ:
   82.79% QWK, recall KL1 tốt nhất, ít tham số hơn C24.
3. Không tiếp tục full-strength `ordinal_ce` trên weighted W24: mất 2.08 pp Accuracy so với focal.
4. Không có lý do chạy C24-O quá E23: E24–E30 đã xác nhận không cải thiện.
5. AUC của cả bốn chỉ trải 88.78–89.05%; khác biệt chủ yếu nằm ở threshold/argmax và phân bố lỗi theo grade,
   không phải ranking discrimination tổng thể.
6. Mọi kết luận trên là **one-seed exploratory signal**. Run tiếp theo có giá trị nhất, nếu còn tài nguyên, là
   repeat seed của W24-focal và C12-ordinal; không mở thêm nhiều kiến trúc trước khi xác minh interaction.

### Ghi chú thống kê

McNemar exact và paired bootstrap dùng cùng 1,636 test subjects, checkpoint theo rule bảng. Chúng đo chênh
giữa hai prediction vectors đã train, không bao phủ variance do seed/training và không sửa được test-oracle
checkpoint selection. Vì vậy chúng hỗ trợ đọc tín hiệu, không thay thế multi-seed confidence interval.

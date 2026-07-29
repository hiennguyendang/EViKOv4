# Tiến độ thực nghiệm trên server hungph

> Tự động cập nhật: **2026-07-28 15:12:44 UTC** · Protocol: batch 8 thật, BF16 AMP, NW8, seed 42, 30 epochs.
> Với mỗi run, bảng chọn checkpoint có **test Accuracy cao hơn** giữa `best_acc.pt` và `best_kappa.pt`; mọi metric trên một hàng lấy đồng bộ từ checkpoint đó. Nếu hòa, ưu tiên `best_acc.pt`.
> Kappa được hiển thị theo phần trăm như slide tham chiếu.
> **Lưu ý phương pháp:** đây là bảng exploratory/test-selected (oracle giữa hai checkpoint), không phải protocol test mù để báo cáo kết quả cuối trong paper.

**Tổng quan:** ✅ 49 hoàn tất · 🔄 0 đang chạy · ❌ 4 lỗi · ⏳ 7 chờ.

| Method | Model | Accuracy ↑ | Kappa ↑ | Macro AUC ↑ | TrainableParams ↓ | Storage size ↓ | Peak GPU memory ↓ | Status | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Full Fine-tuning | ViT-B (2021) | 39.18 % | 1.68 % | 66.57 % | 88.161.797 | 336.35 MB | 12.46 GB | ✅ DONE | `best_acc.pt` |
| Full Fine-tuning | Swin-Tiny / SuPreM (2021) | — | — | — | — | — | — | ❌ FAILED — OOM/NVML | — |
| Full Fine-tuning | **ResNet18 (2015)** | 65.95 % | 81.17 % | 88.47 % | 33.162.565 | 126.52 MB | 3.68 GB | ✅ DONE | `best_acc.pt` |
| Full Fine-tuning | **DenseNet121 (2017)** | **67.91 %** | **84.02 %** | **89.92 %** | 11.247.749 | 43.02 MB | 10.94 GB | ✅ DONE | `best_kappa.pt` |
| Full Fine-tuning | **MobileNetV2 (2018)** | 66.14 % | 81.91 % | 88.88 % | 2.358.725 | 9.04 MB | 9.76 GB | ✅ DONE | `best_acc.pt` |
| Full Fine-tuning | EfficientNet-B0 (2019) | 60.27 % | 73.98 % | 85.55 % | 4.694.785 | 17.97 MB | **1.55 GB** | ✅ DONE | `best_acc.pt` |
| PEFT | VPT (2022) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | AdaptFormer (2022) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | ConvPass (2022) | 65.22 % | 79.15 % | 88.67 % | 778.757 | 3.02 MB | 9.18 GB | ✅ DONE | `best_acc.pt` |
| PEFT | DVPT (2025) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | EVP (2023) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | ViT-LoRA (2023) | 55.68 % | 64.17 % | 82.44 % | 151.301 | 0.59 MB | 11.08 GB | ✅ DONE | `best_acc.pt` |
| PEFT | SSF (2022) | 60.76 % | 76.07 % | 86.22 % | 209.669 | 0.84 MB | 11.68 GB | ✅ DONE | `best_acc.pt` |
| PEFT | **Ours (Old / EViKO-v3)** | 64.55 % | 81.54 % | 88.52 % | 1.245.485 | 4.82 MB | 9.30 GB | ✅ DONE | `best_kappa.pt` |
| PEFT | **Ours (New / DenseTransformer)** | 66.14 % | 82.80 % | 88.77 % | 1.245.485 | 4.82 MB | 9.30 GB | ✅ DONE | `best_kappa.pt` |
| PEFT | Ours (DenseSwin2) | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B1 — bus before dropout | 65.46 % | 81.30 % | 88.40 % | 1.245.485 | 4.82 MB | 9.30 GB | ✅ DONE | `best_kappa.pt` |
| Bridge v3→v4 | B2 — + v4 activation placement | 63.94 % | 81.43 % | 88.25 % | 1.245.485 | 4.82 MB | 9.27 GB | ✅ DONE | `best_kappa.pt` |
| Bridge v3→v4 | B3 — + multi-scale Conv3D | 64.98 % | 78.54 % | 88.08 % | 1.578.029 | 6.12 MB | 9.28 GB | ✅ DONE | `best_acc.pt` |
| Bridge v3→v4 | B4 — + patch-only dense bus | 65.59 % | 80.98 % | 88.17 % | 1.578.029 | 6.12 MB | 9.28 GB | ✅ DONE | `best_acc.pt` |
| Bridge v3→v4 | B5 — + single down-projection | 65.95 % | 80.80 % | 88.28 % | 1.196.333 | 4.65 MB | 9.25 GB | ✅ DONE | `best_acc.pt` |
| Bridge v3→v4 | B6 — + learned weighted-sum bus | 65.22 % | 81.25 % | — | 1.122.893 | 4.37 MB | 9.19 GB | ✅ DONE | `best_kappa.pt` |
| Bridge v3→v4 | B7 — + adapter dropout 0.1 | 63.75 % | 80.27 % | — | 1.122.893 | 4.37 MB | 9.19 GB | ✅ DONE | `best_kappa.pt` |
| Bridge v3→v4 | B8 — + v4 uniform/mean patch inflation | 65.04 % | 81.01 % | — | 1.122.893 | 4.37 MB | 9.19 GB | ✅ DONE | `best_kappa.pt` |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal loss** | 64.98 % | 79.59 % | 87.75 % | 1.245.485 | 4.82 MB | 9.32 GB | ✅ DONE | `best_acc.pt` |
| v3 targeted ablation | **DenseTransformer-v3 + DA-VPT** | 63.94 % | 81.35 % | — | 1.291.565 | 5.00 MB | 10.26 GB | ✅ DONE | `best_kappa.pt` |
| v3 targeted ablation | **DenseTransformer-v3 + prebus noshare** | 64.85 % | 81.74 % | 88.26 % | 1.275.838 | 4.95 MB | 10.25 GB | ✅ DONE | `best_acc.pt` |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + DA-VPT** | 64.49 % | 81.65 % | — | 1.291.565 | 5.00 MB | 10.26 GB | ✅ DONE | `best_kappa.pt` |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + prebus noshare** | — | — | — | — | — | — | ❌ FAILED | — |
| v3 targeted ablation | **DenseTransformer-v3 + prebus noshare + ML** | — | — | — | — | — | — | ❌ FAILED | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + prebus noshare + ML** | — | — | — | — | — | — | ❌ FAILED | — |
| v3 targeted ablation | **DenseTransformer-v3 focal control (current source)** | 64.61 % | 82.38 % | — | 1.245.485 | 4.82 MB | 9.32 GB | ✅ DONE | `best_kappa.pt` |
| v3 targeted ablation | **DenseTransformer-v3 CE control** | 65.10 % | 81.71 % | — | 1.245.485 | 4.82 MB | 9.32 GB | ✅ DONE | `best_kappa.pt` |
| v3 targeted ablation | **DenseTransformer-v3 focal + ordinal penalty 0.1** | 65.40 % | 79.33 % | 88.08 % | 1.245.485 | 4.82 MB | 9.32 GB | ✅ DONE | `best_acc.pt` |
| v3 targeted ablation | **DenseTransformer-v3 focal + ordinal penalty 0.25** | 64.98 % | 79.42 % | 87.94 % | 1.245.485 | 4.82 MB | 9.32 GB | ✅ DONE | `best_acc.pt` |
| v3 targeted ablation | **v4-core concat + 3DINO focal (not a pure v3 backbone swap)** | 65.65 % | 82.95 % | — | 2.930.773 | 11.35 MB | 7.56 GB | ⚠️ INVALID — ran on v4-core; requested experiment was pure v3 backbone swap | `best_acc.pt` |
| v3 targeted ablation | **v4-core concat + 3DINO ordinal (not a pure v3 backbone swap)** | 63.75 % | 82.42 % | — | 2.930.773 | 11.35 MB | 7.56 GB | ⚠️ INVALID — ran on v4-core; requested experiment was pure v3 backbone swap | `best_kappa.pt` |
| Reproducibility | **DenseTransformer repro — concurrent A, fresh E1→E15** | 64.06 % | 78.34 % | 87.13 % | 1.245.485 | 4.82 MB | 9.32 GB | ✅ DONE | `best_acc.pt` |
| Reproducibility | **DenseTransformer repro — concurrent B, fresh E1→E15** | 64.06 % | 78.34 % | 87.13 % | 1.245.485 | 4.82 MB | 9.32 GB | ✅ DONE | `best_acc.pt` |
| Reproducibility | **DenseTransformer repro — solo session (E15)** | 64.06 % | 78.34 % | 87.13 % | 1.245.485 | 4.82 MB | 9.32 GB | ✅ DONE | `best_acc.pt` |
| Backbone swap | **DenseTransformer-v3 legacy + native 3DINO — focal** | 65.95 % | 82.17 % | 89.05 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | `best_acc.pt` |
| Backbone swap | **DenseTransformer-v3 legacy + native 3DINO — focal + ordinal penalty 0.1** | 63.14 % | 82.41 % | 88.90 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | `best_acc.pt` |
| Ordinal formulation | **DenseTransformer-v3 — CORAL ordered-threshold head** | — | — | — | — | — | — | ⚠️ INVALID — abandoned by user at E28; validation accuracy was not competitive | — |
| Ordinal formulation | **DenseTransformer-v3 — CORN conditional ordinal head** | — | — | — | — | — | — | ⚠️ INVALID — abandoned by user at E28; validation accuracy was not competitive | — |
| 3DINO decision-4 | **3DINO + v3 legacy — concat W24 + ordinal-CE** | 66.50 % | 80.92 % | 88.90 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | `best_acc.pt` |
| 3DINO decision-4 | **3DINO + v3 legacy — weighted W24 + ordinal-CE** | 64.67 % | 82.68 % | 88.96 % | 2.796.757 | 10.81 MB | 7.36 GB | ✅ DONE | `best_acc.pt` |
| 3DINO decision-4 | **3DINO + v3 legacy — weighted W24 + focal** | 66.75 % | 82.32 % | 89.05 % | 2.796.757 | 10.81 MB | 7.36 GB | ✅ DONE | `best_acc.pt` |
| 3DINO decision-4 | **3DINO + v3 legacy — concat W12 + ordinal-CE** | 65.95 % | 82.79 % | 88.78 % | 3.090.517 | 11.93 MB | 7.51 GB | ✅ DONE | `best_kappa.pt` |
| EViKO v4 | **EViKO-v4 VPT raw + ML (3DINO)** | 64.98 % | 82.83 % | — | 2.772.181 | 10.75 MB | 7.83 GB | ✅ DONE | `best_kappa.pt` |
| EViKO v4 | **EViKO-v4 ViT-B — weighted sum** | 61.74 % | 77.03 % | — | 1.122.893 | 4.37 MB | 2.72 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | **EViKO-v4 ViT-B — concat** | 61.61 % | 76.29 % | — | 1.190.189 | 4.63 MB | 2.80 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / s2_dense_3dino_s42 | 66.14 % | 82.17 % | — | 2.649.301 | 10.28 MB | 7.28 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / s3_mode_adjacent | 64.61 % | 79.07 % | — | 2.648.149 | 10.28 MB | 7.27 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / s3b_ordinal | 66.81 % | 82.38 % | — | 2.649.301 | 10.28 MB | 7.28 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / v4x_dualbus_gated_noshare | 65.89 % | 82.49 % | — | 2.732.815 | 10.63 MB | 7.40 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / v4x_dualbus_gated_shared | 65.10 % | 81.68 % | — | 2.715.407 | 10.56 MB | 7.40 GB | ✅ DONE | `best_kappa.pt` |
| EViKO v4 | EViKO-v4 / v4x_dualbus_gated_shared_baseml | — | — | — | 2.715.407 | 10.56 MB | — | ⏳ PENDING | — |
| EViKO v4 | EViKO-v4 / v4x_postbus_noshare | 65.10 % | 81.77 % | — | 2.701.286 | 10.49 MB | 7.38 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / v4x_postbus_shared | 63.51 % | 78.54 % | — | 2.683.878 | 10.43 MB | 7.38 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / v4x_prebus_noshare | 65.46 % | 81.57 % | — | 2.701.286 | 10.49 MB | 7.38 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / v4x_prebus_shared | 66.08 % | 82.44 % | — | 2.683.878 | 10.43 MB | 7.38 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / v4x_vpt_raw | 64.91 % | 82.13 % | — | 2.772.181 | 10.75 MB | 7.37 GB | ✅ DONE | `best_kappa.pt` |
| EViKO v4 | EViKO-v4 / v4x_vpt_raw_only | 55.87 % | 67.55 % | — | **128.005** | **0.49 MB** | 6.49 GB | ✅ DONE | `best_acc.pt` |
| EViKO v4 | EViKO-v4 / v4x_vpt_raw_only_ml | — | — | — | **128.005** | **0.49 MB** | — | ⏳ PENDING | — |

## Ghi chú vận hành

- `Peak GPU memory` dùng peak allocated để cùng cách trình bày với slide cũ; reserved có thể cao hơn.
- `Checkpoint` là checkpoint có Accuracy trên test cao hơn; các metric trong hàng không được trộn giữa hai checkpoint.
- Vì checkpoint được chọn bằng test Accuracy, các số này có optimistic selection bias; báo cáo cuối nên chốt checkpoint bằng validation.
- Số in đậm là tốt nhất trong các run `DONE`: Accuracy/Kappa/Macro AUC cao nhất; Params/Storage/Peak GPU thấp nhất.
- Swin hiện được ghi nhận lỗi OOM/NVML; scheduler không coi đây là kết quả hoàn tất.
- Các biến thể 3DINO-v4 mới sẽ tự xuất hiện khi scheduler tạo output/log cho chúng.
- File này được sinh bởi `code/update_hungph_results.py`; không sửa số liệu bằng tay.

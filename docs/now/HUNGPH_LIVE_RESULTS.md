# Tiến độ thực nghiệm trên server hungph

> Tự động cập nhật: **2026-08-14 11:02:41 UTC** · Protocol: batch 8 thật, BF16 AMP, NW8, seed 42, 30 epochs.
> Kết quả được tách cố định theo checkpoint; không chọn checkpoint bằng metric test.
> Kappa được hiển thị theo phần trăm như slide tham chiếu.
> Run `H1_final_winner_beta100_lambda020` giữ batch 8, copy kiến trúc thắng giữa G2/G4 và chỉ đổi `ml_beta=.10`, `ml_lambda=.02`; run này không tham gia chọn kiến trúc.

**Tổng quan:** ✅ 31 hoàn tất · 🔄 0 đang chạy · ❌ 1 lỗi · ⏳ 30 chờ.

## Bảng 1 — Best validation Accuracy (`best_acc.pt`)

| Method | Model | Accuracy ↑ | Kappa ↑ | Macro AUC ↑ | TrainableParams ↓ | Storage size ↓ | Peak GPU memory ↓ | Run status | Full test artifacts |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Full Fine-tuning | ViT-B (2021) | 39.18 % | 1.68 % | 66.57 % | 88.161.797 | 336.35 MB | 12.46 GB | ✅ DONE | ✅ FULL |
| Full Fine-tuning | Swin-Tiny / SuPreM (2021) | — | — | — | — | — | — | ❌ FAILED — OOM/NVML | — |
| Full Fine-tuning | **ResNet18 (2015)** | 65.95 % | 81.17 % | 88.47 % | 33.162.565 | 126.52 MB | 3.68 GB | ✅ DONE | ✅ FULL |
| Full Fine-tuning | **DenseNet121 (2017)** | **67.11 %** | 81.81 % | **89.95 %** | 11.247.749 | 43.02 MB | 10.94 GB | ✅ DONE | ✅ FULL |
| Full Fine-tuning | **MobileNetV2 (2018)** | 66.14 % | 81.91 % | 88.88 % | 2.358.725 | 9.04 MB | 9.76 GB | ✅ DONE | ✅ FULL |
| Full Fine-tuning | EfficientNet-B0 (2019) | 60.27 % | 73.98 % | 85.55 % | 4.694.785 | 17.97 MB | **1.55 GB** | ✅ DONE | ✅ FULL |
| PEFT | VPT (2022) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | AdaptFormer (2022) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | ConvPass (2022) | 65.22 % | 79.15 % | 88.67 % | 778.757 | 3.02 MB | 9.18 GB | ✅ DONE | ✅ FULL |
| PEFT | DVPT (2025) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | EVP (2023) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | ViT-LoRA (2023) | 55.68 % | 64.17 % | 82.44 % | **151.301** | **0.59 MB** | 11.08 GB | ✅ DONE | ✅ FULL |
| PEFT | SSF (2022) | 60.76 % | 76.07 % | 86.22 % | 209.669 | 0.84 MB | 11.68 GB | ✅ DONE | ✅ FULL |
| PEFT | **Ours (Old / EViKO-v3)** | 63.75 % | 77.09 % | 87.57 % | 1.245.485 | 4.82 MB | 9.30 GB | ✅ DONE | ✅ FULL |
| PEFT | **Ours (New / DenseTransformer)** | 65.65 % | 79.04 % | 88.14 % | 1.245.485 | 4.82 MB | 9.30 GB | ✅ DONE | ✅ FULL |
| PEFT | Ours (DenseSwin2) | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B1 — bus before dropout | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B2 — + v4 activation placement | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B3 — + multi-scale Conv3D | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B4 — + patch-only dense bus | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B5 — + single down-projection | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B6 — + learned weighted-sum bus | 63.51 % | 79.68 % | 87.83 % | 1.122.893 | 4.37 MB | 9.19 GB | ✅ DONE | ✅ FULL |
| Bridge v3→v4 | B7 — + adapter dropout 0.1 | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B8 — + v4 uniform/mean patch inflation | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal loss** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + DA-VPT** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + prebus noshare** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + DA-VPT** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + prebus noshare** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + prebus noshare + ML** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + prebus noshare + ML** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 focal control (current source)** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 CE control** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 focal + ordinal penalty 0.1** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 focal + ordinal penalty 0.25** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **v4-core concat + 3DINO focal (not a pure v3 backbone swap)** | — | — | — | — | — | — | ⚠️ INVALID — ran on v4-core; requested experiment was pure v3 backbone swap | — |
| v3 targeted ablation | **v4-core concat + 3DINO ordinal (not a pure v3 backbone swap)** | — | — | — | — | — | — | ⚠️ INVALID — ran on v4-core; requested experiment was pure v3 backbone swap | — |
| Reproducibility | **DenseTransformer repro — concurrent A, fresh E1→E15** | — | — | — | — | — | — | ⏳ PENDING | — |
| Reproducibility | **DenseTransformer repro — concurrent B, fresh E1→E15** | — | — | — | — | — | — | ⏳ PENDING | — |
| Reproducibility | **DenseTransformer repro — solo session (E15)** | — | — | — | — | — | — | ⏳ PENDING | — |
| Backbone swap | **DenseTransformer-v3 legacy + native 3DINO — focal** | 65.95 % | 82.17 % | 89.05 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | ⏳ PENDING |
| Backbone swap | **DenseTransformer-v3 legacy + native 3DINO — focal + ordinal penalty 0.1** | 63.14 % | 82.41 % | 88.90 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | ⏳ PENDING |
| Ordinal formulation | **DenseTransformer-v3 — CORAL ordered-threshold head** | — | — | — | — | — | — | ⚠️ INVALID — abandoned by user at E28; validation accuracy was not competitive | — |
| Ordinal formulation | **DenseTransformer-v3 — CORN conditional ordinal head** | — | — | — | — | — | — | ⚠️ INVALID — abandoned by user at E28; validation accuracy was not competitive | — |
| 3DINO decision-4 | **3DINO + v3 legacy — concat W24 + ordinal-CE** | 66.50 % | 80.92 % | 88.90 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | ⏳ PENDING |
| 3DINO decision-4 | **3DINO + v3 legacy — weighted W24 + ordinal-CE** | 64.67 % | 82.68 % | 88.96 % | 2.796.757 | 10.81 MB | 7.36 GB | ✅ DONE | ⏳ PENDING |
| 3DINO decision-4 | **3DINO + v3 legacy — weighted W24 + focal** | 66.75 % | 82.32 % | 89.05 % | 2.796.757 | 10.81 MB | 7.36 GB | ✅ DONE | ⏳ PENDING |
| 3DINO decision-4 | **3DINO + v3 legacy — concat W12 + ordinal-CE** | — | — | — | — | — | — | ⏳ PENDING | — |
| EViKO v4 | **EViKO-v4 VPT raw + ML (3DINO)** | — | — | — | — | — | — | ⏳ PENDING | — |
| EViKO v4 | **EViKO-v4 ViT-B — weighted sum** | — | — | — | — | — | — | ⏳ PENDING | — |
| EViKO v4 | **EViKO-v4 ViT-B — concat** | — | — | — | — | — | — | ⏳ PENDING | — |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / A1_raw_m5** | 64.79 % | 81.60 % | 88.66 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / B1_c025** | 65.89 % | 81.97 % | 89.13 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / B2_c050** | **67.11 %** | 81.99 % | 89.66 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / B3_c075** | 65.89 % | 81.71 % | 89.03 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / C1_taskgrad_off** | 62.78 % | 81.47 % | 88.34 % | 2.919.637 | 11.28 MB | 7.70 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / D1_headprompt_on** | 66.01 % | **83.25 %** | 89.21 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / E1_ml_last3** | 66.32 % | 82.03 % | 88.64 % | 2.919.637 | 11.28 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / E2_ml_last6** | 64.61 % | 80.75 % | 88.83 % | 2.919.637 | 11.28 MB | 7.66 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / E3_ml_last9** | 65.83 % | 81.52 % | 89.08 % | 2.919.637 | 11.28 MB | 7.77 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / F1_prompt3** | 66.56 % | 81.91 % | 89.13 % | 2.870.485 | 11.09 MB | 7.50 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / G1_joint_c025** | 66.26 % | 82.45 % | 89.13 % | 2.870.485 | 11.09 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / G2_joint_c050** | **67.11 %** | 82.40 % | 89.59 % | 2.870.485 | 11.09 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / G3_joint_c075** | 67.05 % | 82.74 % | 89.70 % | 2.870.485 | 11.09 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / G4_joint_winner_m5** | 65.71 % | 80.58 % | 88.72 % | 2.919.637 | 11.28 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / H1_final_winner_beta100_lambda020 (beta=.10, lambda=.02)** | 66.01 % | 80.83 % | 89.05 % | 2.870.485 | 11.09 MB | 7.55 GB | ✅ DONE | ✅ FULL |

## Bảng 2 — Best validation Kappa (`best_kappa.pt`)

| Method | Model | Accuracy ↑ | Kappa ↑ | Macro AUC ↑ | TrainableParams ↓ | Storage size ↓ | Peak GPU memory ↓ | Run status | Full test artifacts |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Full Fine-tuning | ViT-B (2021) | 37.10 % | 18.68 % | 60.10 % | 88.161.797 | 336.35 MB | 12.46 GB | ✅ DONE | ✅ FULL |
| Full Fine-tuning | Swin-Tiny / SuPreM (2021) | — | — | — | — | — | — | ❌ FAILED — OOM/NVML | — |
| Full Fine-tuning | **ResNet18 (2015)** | 64.91 % | 81.59 % | 88.18 % | 33.162.565 | 126.52 MB | 3.68 GB | ✅ DONE | ✅ FULL |
| Full Fine-tuning | **DenseNet121 (2017)** | **67.91 %** | **84.02 %** | **89.92 %** | 11.247.749 | 43.02 MB | 10.94 GB | ✅ DONE | ✅ FULL |
| Full Fine-tuning | **MobileNetV2 (2018)** | 65.59 % | 81.88 % | 88.95 % | 2.358.725 | 9.04 MB | 9.76 GB | ✅ DONE | ✅ FULL |
| Full Fine-tuning | EfficientNet-B0 (2019) | 58.74 % | 77.85 % | 85.47 % | 4.694.785 | 17.97 MB | **1.55 GB** | ✅ DONE | ✅ FULL |
| PEFT | VPT (2022) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | AdaptFormer (2022) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | ConvPass (2022) | 64.79 % | 82.54 % | 88.65 % | 778.757 | 3.02 MB | 9.18 GB | ✅ DONE | ✅ FULL |
| PEFT | DVPT (2025) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | EVP (2023) | — | — | — | — | — | — | ⏳ PENDING | — |
| PEFT | ViT-LoRA (2023) | 55.68 % | 64.17 % | 82.44 % | **151.301** | **0.59 MB** | 11.08 GB | ✅ DONE | ✅ FULL |
| PEFT | SSF (2022) | 60.64 % | 76.67 % | 86.19 % | 209.669 | 0.84 MB | 11.68 GB | ✅ DONE | ✅ FULL |
| PEFT | **Ours (Old / EViKO-v3)** | 64.55 % | 81.54 % | 88.52 % | 1.245.485 | 4.82 MB | 9.30 GB | ✅ DONE | ✅ FULL |
| PEFT | **Ours (New / DenseTransformer)** | 66.14 % | 82.80 % | 88.77 % | 1.245.485 | 4.82 MB | 9.30 GB | ✅ DONE | ✅ FULL |
| PEFT | Ours (DenseSwin2) | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B1 — bus before dropout | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B2 — + v4 activation placement | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B3 — + multi-scale Conv3D | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B4 — + patch-only dense bus | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B5 — + single down-projection | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B6 — + learned weighted-sum bus | 65.22 % | 81.25 % | 88.22 % | 1.122.893 | 4.37 MB | 9.19 GB | ✅ DONE | ✅ FULL |
| Bridge v3→v4 | B7 — + adapter dropout 0.1 | — | — | — | — | — | — | ⏳ PENDING | — |
| Bridge v3→v4 | B8 — + v4 uniform/mean patch inflation | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal loss** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + DA-VPT** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + prebus noshare** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + DA-VPT** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + prebus noshare** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + prebus noshare + ML** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 + ordinal + prebus noshare + ML** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 focal control (current source)** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 CE control** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 focal + ordinal penalty 0.1** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **DenseTransformer-v3 focal + ordinal penalty 0.25** | — | — | — | — | — | — | ⏳ PENDING | — |
| v3 targeted ablation | **v4-core concat + 3DINO focal (not a pure v3 backbone swap)** | — | — | — | — | — | — | ⚠️ INVALID — ran on v4-core; requested experiment was pure v3 backbone swap | — |
| v3 targeted ablation | **v4-core concat + 3DINO ordinal (not a pure v3 backbone swap)** | — | — | — | — | — | — | ⚠️ INVALID — ran on v4-core; requested experiment was pure v3 backbone swap | — |
| Reproducibility | **DenseTransformer repro — concurrent A, fresh E1→E15** | — | — | — | — | — | — | ⏳ PENDING | — |
| Reproducibility | **DenseTransformer repro — concurrent B, fresh E1→E15** | — | — | — | — | — | — | ⏳ PENDING | — |
| Reproducibility | **DenseTransformer repro — solo session (E15)** | — | — | — | — | — | — | ⏳ PENDING | — |
| Backbone swap | **DenseTransformer-v3 legacy + native 3DINO — focal** | 64.79 % | 82.72 % | 89.33 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | ⏳ PENDING |
| Backbone swap | **DenseTransformer-v3 legacy + native 3DINO — focal + ordinal penalty 0.1** | 63.14 % | 82.41 % | 88.90 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | ⏳ PENDING |
| Ordinal formulation | **DenseTransformer-v3 — CORAL ordered-threshold head** | — | — | — | — | — | — | ⚠️ INVALID — abandoned by user at E28; validation accuracy was not competitive | — |
| Ordinal formulation | **DenseTransformer-v3 — CORN conditional ordinal head** | — | — | — | — | — | — | ⚠️ INVALID — abandoned by user at E28; validation accuracy was not competitive | — |
| 3DINO decision-4 | **3DINO + v3 legacy — concat W24 + ordinal-CE** | 66.32 % | 83.41 % | 89.55 % | 3.385.429 | 13.05 MB | 7.64 GB | ✅ DONE | ⏳ PENDING |
| 3DINO decision-4 | **3DINO + v3 legacy — weighted W24 + ordinal-CE** | 64.67 % | 82.68 % | 88.96 % | 2.796.757 | 10.81 MB | 7.36 GB | ✅ DONE | ⏳ PENDING |
| 3DINO decision-4 | **3DINO + v3 legacy — weighted W24 + focal** | 65.95 % | 82.54 % | 89.19 % | 2.796.757 | 10.81 MB | 7.36 GB | ✅ DONE | ⏳ PENDING |
| 3DINO decision-4 | **3DINO + v3 legacy — concat W12 + ordinal-CE** | — | — | — | — | — | — | ⏳ PENDING | — |
| EViKO v4 | **EViKO-v4 VPT raw + ML (3DINO)** | — | — | — | — | — | — | ⏳ PENDING | — |
| EViKO v4 | **EViKO-v4 ViT-B — weighted sum** | — | — | — | — | — | — | ⏳ PENDING | — |
| EViKO v4 | **EViKO-v4 ViT-B — concat** | — | — | — | — | — | — | ⏳ PENDING | — |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / A1_raw_m5** | 65.59 % | 82.64 % | 89.10 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / B1_c025** | 65.71 % | 82.06 % | 88.90 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / B2_c050** | 66.99 % | 83.27 % | 89.47 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / B3_c075** | 66.32 % | 82.92 % | 89.44 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / C1_taskgrad_off** | 65.65 % | 82.58 % | 89.06 % | 2.919.637 | 11.28 MB | 7.70 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / D1_headprompt_on** | 65.71 % | 83.14 % | 89.20 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / E1_ml_last3** | 64.18 % | 81.87 % | 88.71 % | 2.919.637 | 11.28 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / E2_ml_last6** | 66.01 % | 83.29 % | 89.25 % | 2.919.637 | 11.28 MB | 7.66 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / E3_ml_last9** | 65.16 % | 82.08 % | 89.31 % | 2.919.637 | 11.28 MB | 7.77 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / F1_prompt3** | 65.71 % | 83.05 % | 89.02 % | 2.870.485 | 11.09 MB | 7.50 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / G1_joint_c025** | 65.89 % | 83.13 % | 89.28 % | 2.870.485 | 11.09 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / G2_joint_c050** | 66.56 % | 82.46 % | 89.72 % | 2.870.485 | 11.09 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / G3_joint_c075** | 67.05 % | 82.74 % | 89.70 % | 2.870.485 | 11.09 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / G4_joint_winner_m5** | 66.38 % | 83.56 % | 89.20 % | 2.919.637 | 11.28 MB | 7.55 GB | ✅ DONE | ✅ FULL |
| 3DINO W24 DA-VPT | **3DINO W24 DA-VPT / H1_final_winner_beta100_lambda020 (beta=.10, lambda=.02)** | 66.75 % | 82.50 % | 89.18 % | 2.870.485 | 11.09 MB | 7.55 GB | ✅ DONE | ⏳ PENDING |

## Ghi chú vận hành

- `Peak GPU memory` dùng peak allocated để cùng cách trình bày với slide cũ; reserved có thể cao hơn.
- Hai bảng cố định lần lượt dùng `best_acc.pt` và `best_kappa.pt`; metric giữa hai checkpoint không bị trộn.
- `FULL` nghĩa là checkpoint đã có metrics đầy đủ, predictions, per-class CSV và confusion matrix riêng.
- Số in đậm là tốt nhất trong các run `DONE`: Accuracy/Kappa/Macro AUC cao nhất; Params/Storage/Peak GPU thấp nhất.
- Swin hiện được ghi nhận lỗi OOM/NVML; scheduler không coi đây là kết quả hoàn tất.
- Các biến thể 3DINO-v4 mới sẽ tự xuất hiện khi scheduler tạo output/log cho chúng.
- File này được sinh bởi `code/update_hungph_results.py`; không sửa số liệu bằng tay.

# Tiến độ thực nghiệm migration 20GB trên server hiện tại

> Tự động cập nhật: **2026-09-22 16:09:45 UTC** · Protocol: physical B8, eval B4, BF16 AMP, train NW4, eval NW2, seed theo từng dòng.
> Các seed khác nhau của cùng model được gộp thành một dòng; metric là mean ± SD mẫu trên các seed đã hoàn tất.
> Đây là bảng canonical duy nhất cho migration 20GB; mỗi lần refresh sẽ ghi đè snapshot cũ. Artifact train/checkpoint không bị ghi đè.

**Tổng quan:** ✅ 8 nhóm hoàn tất · 🔄 0 đang chạy · ❌ 0 lỗi · ⏳ 5 chờ.

## Bảng 1 — Best validation Accuracy (`best_acc.pt`)

| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU ↓ | Status | Full artifacts |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Full Fine-tuning | **ResNet18 (2015)** | 42 | 1/1 | 64.79 % | 81.07 % | 88.48 % | 33.162.565 | 126.52 MB | 3.68 GB | ✅ DONE | 1/1 FULL |
| Full Fine-tuning | **DenseNet121 (2017)** | 42/43/44/45/46 | 5/5 | **68.02 ± 0.51 %** | **83.32 ± 0.79 %** | **89.85 ± 0.17 %** | 11.247.749 | 43.02 MB | 10.94 GB | ✅ DONE | 5/5 FULL |
| Ours | I-JEPA linear probe | 42 | 1/1 | 55.50 % | 63.21 % | 82.06 % | 3.845 | 0.02 MB | 0.98 GB | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA + DenseBus Concat | 42/43/44 | 2/3 | 63.69 ± 2.51 % | 77.58 ± 1.80 % | 86.80 ± 1.39 % | 1.245.485 | 4.82 MB | 2.82 GB | ⏳ PARTIAL (2/3) | 2/3 FULL |
| Ours | **I-JEPA + DenseBus Weighted Sum** | 42/43/44 | 1/3 | 64.98 % | 78.88 % | 87.71 % | 1.098.317 | 4.26 MB | 2.76 GB | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | I-JEPA + DenseBus Concat + DA-VPT B2_c050 | 42 | 1/1 | 65.65 % | 79.50 % | 87.86 % | 1.291.565 | 5.00 MB | 2.90 GB | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA no-adapter + DA-VPT B2_c050 | 42 | 1/1 | 60.94 % | 73.42 % | 85.04 % | 49.925 | 0.19 MB | 2.45 GB | ✅ DONE | 1/1 FULL |
| Ours | **3DINO + DenseBus Weighted Sum** | 42/43/44/45/46 | 1/5 | 64.98 % | 81.51 % | 88.69 % | 2.796.757 | 10.81 MB | 7.39 GB | ⏳ PARTIAL (1/5) | 1/5 FULL |
| Ours | 3DINO + DenseBus Weighted Sum R1 | 42/43/44 | 1/3 | 66.87 % | 82.09 % | 89.28 % | 2.796.757 | 10.81 MB | 7.39 GB | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | 3DINO + DenseBus Concat | 42 | 1/1 | 65.89 % | 81.39 % | 89.24 % | 3.385.429 | 13.05 MB | 7.67 GB | ✅ DONE | 1/1 FULL |
| Ours | **3DINO winner + DA-VPT B2_c050** | 42 | 1/1 | 67.60 % | 82.00 % | 89.48 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | 1/1 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT E1_ml_last3_c050 | 42 | 1/1 | 67.24 % | 82.25 % | 89.53 % | 2.919.637 | 11.28 MB | 7.55 GB | ✅ DONE | 1/1 FULL |

## Bảng 2 — Best validation Kappa (`best_kappa.pt`)

| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU ↓ | Status | Full artifacts |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Full Fine-tuning | **ResNet18 (2015)** | 42 | 1/1 | 64.18 % | 81.37 % | 88.40 % | 33.162.565 | 126.52 MB | 3.68 GB | ✅ DONE | 1/1 FULL |
| Full Fine-tuning | **DenseNet121 (2017)** | 42/43/44/45/46 | 5/5 | **67.62 ± 1.04 %** | **83.87 ± 0.37 %** | **89.79 ± 0.17 %** | 11.247.749 | 43.02 MB | 10.94 GB | ✅ DONE | 5/5 FULL |
| Ours | I-JEPA linear probe | 42 | 1/1 | 56.17 % | 63.90 % | 81.95 % | 3.845 | 0.02 MB | 0.98 GB | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA + DenseBus Concat | 42/43/44 | 2/3 | 64.55 ± 1.30 % | 79.30 ± 0.63 % | 87.31 ± 0.67 % | 1.245.485 | 4.82 MB | 2.82 GB | ⏳ PARTIAL (2/3) | 2/3 FULL |
| Ours | **I-JEPA + DenseBus Weighted Sum** | 42/43/44 | 1/3 | 64.98 % | 78.88 % | 87.71 % | 1.098.317 | 4.26 MB | 2.76 GB | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | I-JEPA + DenseBus Concat + DA-VPT B2_c050 | 42 | 1/1 | 65.65 % | 79.50 % | 87.86 % | 1.291.565 | 5.00 MB | 2.90 GB | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA no-adapter + DA-VPT B2_c050 | 42 | 1/1 | 60.94 % | 73.42 % | 85.04 % | 49.925 | 0.19 MB | 2.45 GB | ✅ DONE | 1/1 FULL |
| Ours | **3DINO + DenseBus Weighted Sum** | 42/43/44/45/46 | 1/5 | 66.69 % | 83.08 % | 89.08 % | 2.796.757 | 10.81 MB | 7.39 GB | ⏳ PARTIAL (1/5) | 1/5 FULL |
| Ours | 3DINO + DenseBus Weighted Sum R1 | 42/43/44 | 1/3 | 66.87 % | 82.09 % | 89.28 % | 2.796.757 | 10.81 MB | 7.39 GB | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | 3DINO + DenseBus Concat | 42 | 1/1 | 66.08 % | 80.39 % | 88.91 % | 3.385.429 | 13.05 MB | 7.67 GB | ✅ DONE | 1/1 FULL |
| Ours | **3DINO winner + DA-VPT B2_c050** | 42 | 1/1 | 66.99 % | 82.40 % | 89.41 % | 2.919.637 | 11.28 MB | 7.51 GB | ✅ DONE | 1/1 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT E1_ml_last3_c050 | 42 | 1/1 | 67.48 % | 82.74 % | 89.54 % | 2.919.637 | 11.28 MB | 7.55 GB | ✅ DONE | 1/1 FULL |

## Ghi chú

- `Done` là số seed đã có `test_evaluation/test_metrics.json` trên tổng số seed khai báo.
- `FULL` yêu cầu test metrics, confusion matrix, per-class CSV và predictions của checkpoint tương ứng.
- Accuracy/Kappa/AUC là mean ± SD mẫu trên seed đã hoàn tất; một seed thì SD để `—`.
- Không dùng test metric để chọn checkpoint.
- Nguồn baseline: `/network-volume/evk/output/migration_20gb_20260917/baselines/`; nguồn queue hiện tại: `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/`.

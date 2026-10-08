# Tiến độ thực nghiệm migration 20GB trên server hiện tại

> Tự động cập nhật: **2026-10-08 15:04:00 UTC** · Protocol: physical B8, eval B4, BF16 AMP, train NW4, eval NW2, seed theo từng dòng.
> Các seed khác nhau của cùng model được gộp thành một dòng; metric là mean ± SD mẫu trên các seed đã hoàn tất.
> Đây là bảng canonical duy nhất cho migration 20GB; mỗi lần refresh sẽ ghi đè snapshot cũ. Artifact train/checkpoint không bị ghi đè.

**Tổng quan:** ✅ 19 nhóm có đủ test artifacts · ⚠️ 1 nhóm dừng train thủ công · 🔄 0 đang chạy · ❌ 0 lỗi · ⏳ 9 chờ.

## Bảng 1 — Best validation Accuracy (`best_acc.pt`)

| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU ↓ | Input pipeline in meta | Status | Full artifacts |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| Full Fine-tuning | **ResNet18 (2015)** | 42 | 1/1 | 64.79 % | 81.07 % | 88.48 % | 33.162.565 | 126.52 MB | 3.68 GB | unspecified | ✅ DONE | 1/1 FULL |
| Full Fine-tuning | **DenseNet121 scratch + ijepa_r1** | 42/43/44/45/46 | 5/5 | **67.44 ± 0.82 %** | 82.17 ± 0.66 % | 89.51 ± 0.39 % | 11.247.749 | 43.02 MB | 10.94 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| SSL transfer | DenseNet121 MoCo v2 + linear probe R1 | 42 | 1/1 | 50.92 % | 54.77 % | 76.38 % | 5.125 | 0.02 MB | 1.66 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| SSL transfer | DenseNet121 MoCo v2 E100 + partial fine-tuning R1 | 42 | 1/1 | 58.99 % | 70.93 % | 83.71 % | 3.344.901 | 12.79 MB | 1.69 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| SSL transfer | DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 42/43/44/45/46 | 5/5 | 66.97 ± 0.58 % | **82.60 ± 0.61 %** | **89.56 ± 0.36 %** | 11.247.749 | 43.03 MB | 10.94 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| Ours | I-JEPA linear probe | 42 | 1/1 | 55.50 % | 63.21 % | 82.06 % | 3.845 | 0.02 MB | 0.98 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA + DenseBus Concat | 42/43/44 | 1/3 | 65.46 % | 78.85 % | 87.78 % | 1.245.485 | 4.82 MB | 2.82 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | **I-JEPA + DenseBus Weighted Sum** | 42/43/44 | 1/3 | 64.98 % | 78.88 % | 87.71 % | 1.098.317 | 4.26 MB | 2.76 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | I-JEPA + DenseBus Concat + DA-VPT B2_c050 | 42 | 1/1 | 65.65 % | 79.50 % | 87.86 % | 1.291.565 | 5.00 MB | 2.90 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA no-adapter + DA-VPT B2_c050 | 42 | 1/1 | 60.94 % | 73.42 % | 85.04 % | 49.925 | 0.19 MB | 2.45 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | **3DINO + DenseBus Weighted Sum (legacy pipeline)** | 42/43/44/45/46 | 1/5 | 64.98 % | 81.51 % | 88.69 % | 2.796.757 | 10.81 MB | 7.39 GB | legacy_torchio | ⏳ PARTIAL (1/5) | 1/5 FULL |
| Ours | **3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline)** | 42/43/44 | 0/3 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/3 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1 | 42/43 | 2/2 | 66.72 ± 1.43 % | 81.47 ± 0.31 % | 89.30 ± 0.23 % | 2.870.485 | 11.09 MB | 7.55 GB | ijepa_r1 | ✅ DONE | 2/2 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT F1_prompt3 R1 (M3, c=.050) | 42/43/44/45/46 | 5/5 | 66.66 ± 0.75 % | 81.32 ± 0.90 % | 89.20 ± 0.24 % | 2.870.485 | 11.09 MB | 7.50 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT A1_raw_m5 R1 (M5, ML off) | 42 | 1/1 | 66.81 % | 82.26 % | 89.33 % | 2.919.637 | 11.28 MB | 7.51 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 42/43/44/45/46 | 5/5 | 67.16 ± 0.54 % | 81.76 ± 0.37 % | 89.22 ± 0.34 % | 2.919.637 | 11.28 MB | 7.51 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| Optional control | 3DINO + DenseBus Weighted Sum R1 | 42/43/44 | 1/3 | 66.87 % | 82.09 % | 89.28 % | 2.796.757 | 10.81 MB | 7.39 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
| PEFT | Native 3DINO SSF R1 | 42 | 1/1 | 61.55 % | 74.94 % | 85.80 % | 549.893 | 2.18 MB | 13.08 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| PEFT | Native 3DINO ConvPass R1 | 42 | 1/1 | 67.36 % | 81.35 % | 88.97 % | 1.960.453 | 7.57 MB | 7.21 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| PEFT | ConvPass (2022) | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| PEFT | ViT-LoRA (2023) | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| Ours | **Old / EViKO-v3** | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| Ours | **New / DenseTransformer** | 42/43/44 | 0/3 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/3 FULL |
| Ours | 3DINO linear probe R1 | 42 | 1/1 | 50.24 % | 56.11 % | 78.11 % | 5.125 | 0.02 MB | 1.85 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO no-adapter + DA-VPT B2_c050 R1 | 42 | 1/1 | 60.02 % | 73.88 % | 85.61 % | 128.005 | 0.49 MB | 6.54 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO no-adapter + Generator/Lite-GRU R1 | 42 | 1/1 | 61.49 % | 74.54 % | 86.02 % | 11.679.005 | 44.64 MB | — | ijepa_r1 | ⚠️ TESTED; TRAIN STOPPED BY USER AFTER E29 | 1/1 FULL |
| Ours | 3DINO no-adapter + ViaPT C3 + B2-style ML R1 | 42 | 1/1 | 56.30 % | 64.97 % | 82.24 % | 3.286.661 | 12.54 MB | 6.68 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO + DenseBus Concat | 42 | 1/1 | 65.89 % | 81.39 % | 89.24 % | 3.385.429 | 13.05 MB | 7.67 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |

## Bảng 2 — Best validation Kappa (`best_kappa.pt`)

| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU ↓ | Input pipeline in meta | Status | Full artifacts |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| Full Fine-tuning | **ResNet18 (2015)** | 42 | 1/1 | 64.18 % | 81.37 % | 88.40 % | 33.162.565 | 126.52 MB | 3.68 GB | unspecified | ✅ DONE | 1/1 FULL |
| Full Fine-tuning | **DenseNet121 scratch + ijepa_r1** | 42/43/44/45/46 | 5/5 | **67.15 ± 1.16 %** | 82.43 ± 0.41 % | 89.38 ± 0.58 % | 11.247.749 | 43.02 MB | 10.94 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| SSL transfer | DenseNet121 MoCo v2 + linear probe R1 | 42 | 1/1 | 49.88 % | 55.33 % | 75.88 % | 5.125 | 0.02 MB | 1.66 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| SSL transfer | DenseNet121 MoCo v2 E100 + partial fine-tuning R1 | 42 | 1/1 | 58.62 % | 71.94 % | 83.73 % | 3.344.901 | 12.79 MB | 1.69 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| SSL transfer | DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 42/43/44/45/46 | 5/5 | 66.61 ± 1.00 % | 83.02 ± 0.23 % | **89.51 ± 0.49 %** | 11.247.749 | 43.03 MB | 10.94 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| Ours | I-JEPA linear probe | 42 | 1/1 | 56.17 % | 63.90 % | 81.95 % | 3.845 | 0.02 MB | 0.98 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA + DenseBus Concat | 42/43/44 | 1/3 | 65.46 % | 78.85 % | 87.78 % | 1.245.485 | 4.82 MB | 2.82 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | **I-JEPA + DenseBus Weighted Sum** | 42/43/44 | 1/3 | 64.98 % | 78.88 % | 87.71 % | 1.098.317 | 4.26 MB | 2.76 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | I-JEPA + DenseBus Concat + DA-VPT B2_c050 | 42 | 1/1 | 65.65 % | 79.50 % | 87.86 % | 1.291.565 | 5.00 MB | 2.90 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA no-adapter + DA-VPT B2_c050 | 42 | 1/1 | 60.94 % | 73.42 % | 85.04 % | 49.925 | 0.19 MB | 2.45 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | **3DINO + DenseBus Weighted Sum (legacy pipeline)** | 42/43/44/45/46 | 1/5 | 66.69 % | **83.08 %** | 89.08 % | 2.796.757 | 10.81 MB | 7.39 GB | legacy_torchio | ⏳ PARTIAL (1/5) | 1/5 FULL |
| Ours | **3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline)** | 42/43/44 | 0/3 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/3 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1 | 42/43 | 2/2 | 65.92 ± 2.38 % | 82.25 ± 1.39 % | 89.12 ± 0.35 % | 2.870.485 | 11.09 MB | 7.55 GB | ijepa_r1 | ✅ DONE | 2/2 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT F1_prompt3 R1 (M3, c=.050) | 42/43/44/45/46 | 5/5 | 65.60 ± 2.04 % | 82.50 ± 0.50 % | 89.00 ± 0.41 % | 2.870.485 | 11.09 MB | 7.50 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT A1_raw_m5 R1 (M5, ML off) | 42 | 1/1 | 66.81 % | 82.26 % | 89.33 % | 2.919.637 | 11.28 MB | 7.51 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 42/43/44/45/46 | 5/5 | 65.18 ± 1.99 % | 82.35 ± 0.67 % | 89.00 ± 0.48 % | 2.919.637 | 11.28 MB | 7.51 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| Optional control | 3DINO + DenseBus Weighted Sum R1 | 42/43/44 | 1/3 | 66.87 % | 82.09 % | 89.28 % | 2.796.757 | 10.81 MB | 7.39 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
| PEFT | Native 3DINO SSF R1 | 42 | 1/1 | 62.10 % | 76.14 % | 86.04 % | 549.893 | 2.18 MB | 13.08 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| PEFT | Native 3DINO ConvPass R1 | 42 | 1/1 | 65.53 % | 82.09 % | 89.03 % | 1.960.453 | 7.57 MB | 7.21 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| PEFT | ConvPass (2022) | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| PEFT | ViT-LoRA (2023) | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| Ours | **Old / EViKO-v3** | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| Ours | **New / DenseTransformer** | 42/43/44 | 0/3 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/3 FULL |
| Ours | 3DINO linear probe R1 | 42 | 1/1 | 51.47 % | 57.97 % | 78.15 % | 5.125 | 0.02 MB | 1.85 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO no-adapter + DA-VPT B2_c050 R1 | 42 | 1/1 | 59.78 % | 74.37 % | 85.60 % | 128.005 | 0.49 MB | 6.54 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO no-adapter + Generator/Lite-GRU R1 | 42 | 1/1 | 61.49 % | 74.54 % | 86.02 % | 11.679.005 | 44.64 MB | — | ijepa_r1 | ⚠️ TESTED; TRAIN STOPPED BY USER AFTER E29 | 1/1 FULL |
| Ours | 3DINO no-adapter + ViaPT C3 + B2-style ML R1 | 42 | 1/1 | 56.54 % | 67.56 % | 82.03 % | 3.286.661 | 12.54 MB | 6.68 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO + DenseBus Concat | 42 | 1/1 | 66.08 % | 80.39 % | 88.91 % | 3.385.429 | 13.05 MB | 7.67 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |

## Run-folder audit

Artifact status is read from the declared queue paths below. `TEST METRICS PRESENT` means the test metrics file exists; it does not certify command/hash or pipeline equivalence. A user-stopped run is marked separately even after its saved checkpoints are tested.

| Model | Seed | Run folder | Input pipeline in meta | Artifact status | best_acc | best_kappa | last | FULL |
|---|---:|---|---|---|---|---|---|---|
| ResNet18 (2015) | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/resnet18_seed42` | `unspecified` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 scratch + ijepa_r1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 scratch + ijepa_r1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed43` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 scratch + ijepa_r1 | 44 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed44` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 scratch + ijepa_r1 | 45 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed45` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 scratch + ijepa_r1 | 46 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed46` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 MoCo v2 + linear probe R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_linear_probe_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 MoCo v2 E100 + partial fine-tuning R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_partial_finetune_e100_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed43` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 44 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed44` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 45 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed45` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 46 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed46` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| I-JEPA linear probe | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_linear_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| I-JEPA + DenseBus Concat | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_concat_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| I-JEPA + DenseBus Concat | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_concat_seed43` | `unspecified` | PENDING | — | — | — | — |
| I-JEPA + DenseBus Concat | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_concat_seed44` | `unspecified` | PENDING | — | — | — | — |
| I-JEPA + DenseBus Weighted Sum | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_weighted_sum_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| I-JEPA + DenseBus Weighted Sum | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_weighted_sum_seed43` | `unspecified` | PENDING | — | — | — | — |
| I-JEPA + DenseBus Weighted Sum | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_weighted_sum_seed44` | `unspecified` | PENDING | — | — | — | — |
| I-JEPA + DenseBus Concat + DA-VPT B2_c050 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_concat_davpt_b2_c050_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| I-JEPA no-adapter + DA-VPT B2_c050 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_no_adapter_davpt_b2_c050_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed42` | `legacy_torchio` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed43` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed44` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 45 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed45` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 46 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed46` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline) | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_seed42` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline) | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_seed43` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline) | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_seed44` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed43` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT F1_prompt3 R1 (M3, c=.050) | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT F1_prompt3 R1 (M3, c=.050) | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed43` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT F1_prompt3 R1 (M3, c=.050) | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed44` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT F1_prompt3 R1 (M3, c=.050) | 45 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed45` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT F1_prompt3 R1 (M3, c=.050) | 46 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed46` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT A1_raw_m5 R1 (M5, ML off) | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_a1_raw_m5_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_winner_davpt_b2_c050_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed43` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed44_rerun_20261007` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 45 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed45` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 46 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed46` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Weighted Sum R1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_r1_seed43` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum R1 | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_r1_seed44` | `unspecified` | PENDING | — | — | — | — |
| Native 3DINO SSF R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_ssf_native_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| Native 3DINO ConvPass R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_convpass_native_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| ConvPass (2022) | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/convpass_seed42` | `unspecified` | PENDING | — | — | — | — |
| ViT-LoRA (2023) | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/lora_seed42` | `unspecified` | PENDING | — | — | — | — |
| Old / EViKO-v3 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/old_eviko_v3_seed42` | `unspecified` | PENDING | — | — | — | — |
| New / DenseTransformer | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/new_densetransformer_seed42` | `unspecified` | PENDING | — | — | — | — |
| New / DenseTransformer | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/new_densetransformer_seed43` | `unspecified` | PENDING | — | — | — | — |
| New / DenseTransformer | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/new_densetransformer_seed44` | `unspecified` | PENDING | — | — | — | — |
| 3DINO linear probe R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_linear_probe_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO no-adapter + DA-VPT B2_c050 R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_davpt_b2_c050_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO no-adapter + Generator/Lite-GRU R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_generator_litegru_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT; TRAIN STOPPED BY USER AFTER E29 | ✓ | ✓ | ✓ | ✓ |
| 3DINO no-adapter + ViaPT C3 + B2-style ML R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_viapt_c3_ml_b2_c050_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| 3DINO + DenseBus Concat | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_concat_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |

## Ghi chú

- `Done` là số seed đã có `test_evaluation/test_metrics.json` trên tổng số seed khai báo; xem `Run-folder audit` để biết folder, pipeline và checkpoint thực tế.
- `FULL` yêu cầu test metrics, confusion matrix, per-class CSV và predictions của checkpoint tương ứng.
- Các cột `best_acc`, `best_kappa` và `last` chỉ phản ánh checkpoint đã tải về máy hiện tại; thiếu chúng không có nghĩa run chưa được chạy nếu test metrics đã có.
- Accuracy/Kappa/AUC là mean ± SD mẫu trên seed đã hoàn tất; một seed thì SD để `—`.
- B2_c050 R1 gộp các seed lịch sử 42/43 với seed mới 44/45/46 theo yêu cầu; seed 42 thiếu run_provenance, seed 43 dùng source aggregate `287ae999…`, còn các seed mới dùng snapshot hiện hành `59f19793…`. Mean vẫn theo cùng cấu hình B2_c050, nhưng cần đọc kèm khác biệt provenance này.
- F1_prompt3_c050 gộp seed 42 đã hoàn tất với seed mới 43/44/45/46; các run mới giữ nguyên M=3, c=.050, ml_last_n=1, task gradient bật, last_prompt_to_head tắt. F1 seed45 đã dừng ở E25 và sẽ được resume từ `last.pt` đến E30 sau khi F1 seed46 xong.
- B2 seed45 ban đầu dừng sớm tại E25 (patience=10, stale=11). Sau khối F1 seed43–46, queue resume F1 seed45 trước rồi B2 seed45 từ checkpoint E25 cùng tên, giữ optimizer/scheduler/RNG. Snapshot E25 của từng run được lưu riêng trước khi resume; watcher cập nhật cùng seed row và mean ± SD sau khi test bundle E30 mới hoàn tất. Vì code không chấp nhận patience=0, cả hai continuation dùng threshold hiệu dụng 31 để chạy hết năm epoch còn lại.
- Không dùng test metric để chọn checkpoint.
- Nguồn baseline: `/network-volume/evk/output/migration_20gb_20260917/baselines/`; nguồn queue R1/legacy hiện tại: `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/`.

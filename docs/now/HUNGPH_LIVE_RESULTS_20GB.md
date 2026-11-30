# Tiến độ thực nghiệm migration 20GB trên server hiện tại

> Tự động cập nhật: **2026-10-08 15:04:00 UTC** · Protocol: physical B8, eval B4, BF16 AMP, train NW4, eval NW2, seed theo từng dòng.
> Các seed khác nhau của cùng model được gộp thành một dòng; metric là mean ± SD mẫu trên các seed đã hoàn tất.
> Đây là bảng canonical duy nhất cho migration 20GB; mỗi lần refresh sẽ ghi đè snapshot cũ. Artifact train/checkpoint không bị ghi đè.

**Tổng quan:** ✅ 19 nhóm có đủ test artifacts · ⚠️ 1 nhóm dừng train thủ công · 🔄 0 đang chạy · ❌ 0 lỗi · ⏳ 9 chờ.

## Bảng 1 — Best validation Accuracy (`best_acc.pt`)

| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU allocated ↓ | Input pipeline in meta | Status | Full artifacts |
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
| PEFT | Native 3DINO Convpass R1 | 42 | 1/1 | 67.36 % | 81.35 % | 88.97 % | 1.960.453 | 7.57 MB | 7.21 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| PEFT | Convpass (2022) | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| PEFT | ViT-LoRA (2023) | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| Ours | **Old / EViKO-v3** | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
| Ours | **New / DenseTransformer** | 42/43/44 | 0/3 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/3 FULL |
| Ours | 3DINO linear probe R1 | 42 | 1/1 | 50.24 % | 56.11 % | 78.11 % | 5.125 | 0.02 MB | 1.85 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO no-adapter + DA-VPT B2_c050 R1 | 42 | 1/1 | 60.02 % | 73.88 % | 85.61 % | 128.005 | 0.49 MB | 6.54 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO no-adapter + Generator/Lite-GRU R1 | 42 | 1/1 | 61.49 % | 74.54 % | 86.02 % | 11.679.005 | 44.64 MB | — | ijepa_r1 | ⚠️ TESTED; TRAIN STOPPED BY USER AFTER E29 | 1/1 FULL |
| Ours | 3DINO no-adapter + ViaPT C3 + B2-style ML R1 | 42 | 1/1 | 56.30 % | 64.97 % | 82.24 % | 3.286.661 | 12.54 MB | 6.68 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | 3DINO + DenseBus Concat | 42 | 1/1 | 65.89 % | 81.39 % | 89.24 % | 3.385.429 | 13.05 MB | 7.67 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |

## Bảng 2 — Best validation Kappa (`best_kappa.pt`)

| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU allocated ↓ | Input pipeline in meta | Status | Full artifacts |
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
| PEFT | Native 3DINO Convpass R1 | 42 | 1/1 | 65.53 % | 82.09 % | 89.03 % | 1.960.453 | 7.57 MB | 7.21 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| PEFT | Convpass (2022) | 42 | 0/1 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/1 FULL |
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
| Native 3DINO Convpass R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_convpass_native_seed42` | `ijepa_r1` | TEST METRICS PRESENT | ✓ | ✓ | ✓ | ✓ |
| Convpass (2022) | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/convpass_seed42` | `unspecified` | PENDING | — | — | — | — |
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

<!-- BEGIN 80GB LIVE RESULTS -->

## Server 80GB — Full fine-tuning + native 3DINO PEFT

> Mỗi hàng là một nhóm method/backbone riêng; checkpoint được chọn bằng validation Accuracy (`best_acc.pt`) rồi test một lần. SD là độ lệch chuẩn mẫu giữa các seed đạt đủ điều kiện. Peak GPU là bộ nhớ allocated. Mọi PEFT ở đây dùng native 3DINO, R1, seed 42–46; SSF và Convpass được giữ thành các nhóm riêng, không gộp với kết quả server 20GB. Mỗi nhóm seed phải giữ cùng worker profile.
> Artifact root: `/network-volume/hungph/EViKO/output/server_80gb_20261008` · Input pipeline mục tiêu: `ijepa_r1` · Seeds mục tiêu: `42/43/44/45/46`.

| Method | Backbone | Seeds | Done | Test Accuracy | Test QWK | Test Macro AUC | Trainable params | Peak GPU allocated | Pipeline | Workers | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| Full fine-tuning | Native 3DINO ViT-L/24, full fine-tuning | 42/43/44/45/46 | 5/5 | 52.73 ± 0.76% | 61.16 ± 1.64% | 79.04 ± 0.45% | 306.538.501 | 11.79 GB | ijepa_r1 | NW8/EW4 | DONE |
| Full fine-tuning | ImageNet-21k ViT-L/16 inflated to 3D, full fine-tuning | 42/43/44/45/46 | 5/5 | 56.76 ± 2.28% | 67.61 ± 3.04% | 83.15 ± 1.84% | 306.415.621 | 32.93 GB | ijepa_r1 | NW8/EW4 | DONE |
| PEFT | Native 3DINO ViT-L/24 + Raw VPT-Deep | 42/43/44/45/46 | 5/5 | 59.13 ± 0.84% | 72.25 ± 1.75% | 84.44 ± 0.64% | 83.973 | 6.60 GB | ijepa_r1 | NW6/EW3 | DONE |
| PEFT | Native 3DINO ViT-L/24 + LoRA Q/V | 42/43/44/45/46 | 5/5 | 63.31 ± 0.64% | 78.65 ± 0.88% | 87.78 ± 0.47% | 398.341 | 7.21 GB | ijepa_r1 | NW6/EW3 | DONE |
| PEFT | Native 3DINO ViT-L/24 + Adaptformer | 42/43/44/45/46 | 5/5 | 66.12 ± 0.26% | 80.95 ± 0.63% | 89.05 ± 0.31% | 3.226.117 | 6.79 GB | ijepa_r1 | NW6/EW3 | DONE |
| PEFT | Native 3DINO ViT-L/24 + DVPT | 42/43/44/45/46 | 5/5 | 63.90 ± 0.55% | 78.52 ± 0.74% | 88.15 ± 0.24% | 1.115.645 | 8.41 GB | ijepa_r1 | NW6/EW3 | DONE |
| PEFT | Native 3DINO ViT-L/24 + EVP (FFT) | 42/43/44/45/46 | 5/5 | 61.44 ± 0.50% | 74.83 ± 0.71% | 85.93 ± 0.36% | 2.896.389 | 7.26 GB | ijepa_r1 | NW6/EW3 | DONE |
| PEFT | Native 3DINO ViT-L/24 + SSF | 42/43/44/45/46 | 5/5 | 61.32 ± 0.75% | 76.10 ± 0.41% | 86.21 ± 0.12% | 549.893 | 13.09 GB | ijepa_r1 | NW6/EW3 | DONE |
| PEFT | Native 3DINO ViT-L/24 + Convpass | 42/43/44/45/46 | 5/5 | 66.04 ± 1.12% | 80.61 ± 1.46% | 88.82 ± 0.68% | 1.960.453 | 7.25 GB | ijepa_r1 | NW6/EW3 | DONE |

### Seed artifact audit

`DONE` requires matching run-manifest family, method metadata, validation-Accuracy selection, `best_acc.pt`, `test_best_acc` metrics, predictions, confusion matrix, and per-class CSV.

| Method / backbone | Seed | Run folder | Validation selection | best_acc | Best val QWK | last/resume | Full test bundle | Status |
|---|---:|---|---|---|---:|---|---|---|
| Native 3DINO ViT-L/24, full fine-tuning | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/3dino_vitl_native_r1_seed42` | `accuracy` | ✓ | 0.6050 | — | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24, full fine-tuning | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/3dino_vitl_native_r1_seed43` | `accuracy` | ✓ | 0.6162 | — | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24, full fine-tuning | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/3dino_vitl_native_r1_seed44` | `accuracy` | ✓ | 0.5891 | — | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24, full fine-tuning | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/3dino_vitl_native_r1_seed45` | `accuracy` | ✓ | 0.6156 | — | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24, full fine-tuning | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/3dino_vitl_native_r1_seed46` | `accuracy` | ✓ | 0.6009 | — | ✓ | TESTED; FULL BUNDLE |
| ImageNet-21k ViT-L/16 inflated to 3D, full fine-tuning | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/vitl_imagenet21k_r1_seed42` | `accuracy` | ✓ | 0.6608 | — | ✓ | TESTED; FULL BUNDLE |
| ImageNet-21k ViT-L/16 inflated to 3D, full fine-tuning | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/vitl_imagenet21k_r1_seed43` | `accuracy` | ✓ | 0.7218 | — | ✓ | TESTED; FULL BUNDLE |
| ImageNet-21k ViT-L/16 inflated to 3D, full fine-tuning | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/vitl_imagenet21k_r1_seed44` | `accuracy` | ✓ | 0.7042 | — | ✓ | TESTED; FULL BUNDLE |
| ImageNet-21k ViT-L/16 inflated to 3D, full fine-tuning | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/vitl_imagenet21k_r1_seed45` | `accuracy` | ✓ | 0.7040 | — | ✓ | TESTED; FULL BUNDLE |
| ImageNet-21k ViT-L/16 inflated to 3D, full fine-tuning | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/full_ft/vitl_imagenet21k_r1_seed46` | `accuracy` | ✓ | 0.6400 | — | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Raw VPT-Deep | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_vpt_r1_seed42` | `accuracy` | ✓ | 0.7326 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Raw VPT-Deep | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_vpt_r1_seed43` | `accuracy` | ✓ | 0.6987 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Raw VPT-Deep | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_vpt_r1_seed44` | `accuracy` | ✓ | 0.7006 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Raw VPT-Deep | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_vpt_r1_seed45` | `accuracy` | ✓ | 0.7093 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Raw VPT-Deep | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_vpt_r1_seed46` | `accuracy` | ✓ | 0.7130 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + LoRA Q/V | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_lora_r1_seed42` | `accuracy` | ✓ | 0.7859 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + LoRA Q/V | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_lora_r1_seed43` | `accuracy` | ✓ | 0.7848 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + LoRA Q/V | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_lora_r1_seed44` | `accuracy` | ✓ | 0.8004 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + LoRA Q/V | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_lora_r1_seed45` | `accuracy` | ✓ | 0.7811 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + LoRA Q/V | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_lora_r1_seed46` | `accuracy` | ✓ | 0.7827 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Adaptformer | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_adaptformer_r1_seed42` | `accuracy` | ✓ | 0.7946 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Adaptformer | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_adaptformer_r1_seed43` | `accuracy` | ✓ | 0.8028 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Adaptformer | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_adaptformer_r1_seed44` | `accuracy` | ✓ | 0.7976 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Adaptformer | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_adaptformer_r1_seed45` | `accuracy` | ✓ | 0.8108 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Adaptformer | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_adaptformer_r1_seed46` | `accuracy` | ✓ | 0.8110 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + DVPT | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_dvpt_r1_seed42` | `accuracy` | ✓ | 0.7852 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + DVPT | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_dvpt_r1_seed43` | `accuracy` | ✓ | 0.7685 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + DVPT | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_dvpt_r1_seed44` | `accuracy` | ✓ | 0.7838 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + DVPT | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_dvpt_r1_seed45` | `accuracy` | ✓ | 0.7937 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + DVPT | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_dvpt_r1_seed46` | `accuracy` | ✓ | 0.7974 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + EVP (FFT) | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_evp_fft_r1_seed42` | `accuracy` | ✓ | 0.7396 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + EVP (FFT) | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_evp_fft_r1_seed43` | `accuracy` | ✓ | 0.7280 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + EVP (FFT) | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_evp_fft_r1_seed44` | `accuracy` | ✓ | 0.7327 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + EVP (FFT) | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_evp_fft_r1_seed45` | `accuracy` | ✓ | 0.7262 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + EVP (FFT) | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_evp_fft_r1_seed46` | `accuracy` | ✓ | 0.7450 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + SSF | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_ssf_r1_seed42` | `accuracy` | ✓ | 0.7555 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + SSF | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_ssf_r1_seed43` | `accuracy` | ✓ | 0.7467 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + SSF | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_ssf_r1_seed44` | `accuracy` | ✓ | 0.7416 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + SSF | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_ssf_r1_seed45` | `accuracy` | ✓ | 0.7704 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + SSF | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_ssf_r1_seed46` | `accuracy` | ✓ | 0.7590 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Convpass | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_convpass_r1_seed42` | `accuracy` | ✓ | 0.7878 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Convpass | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_convpass_r1_seed43` | `accuracy` | ✓ | 0.8046 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Convpass | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_convpass_r1_seed44` | `accuracy` | ✓ | 0.7922 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Convpass | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_convpass_r1_seed45` | `accuracy` | ✓ | 0.8195 | ✓ | ✓ | TESTED; FULL BUNDLE |
| Native 3DINO ViT-L/24 + Convpass | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/native_3dino_peft/3dino_convpass_r1_seed46` | `accuracy` | ✓ | 0.8068 | ✓ | ✓ | TESTED; FULL BUNDLE |

<!-- END 80GB LIVE RESULTS -->

<!-- BEGIN POST PEFT R1 QUEUE RESULTS -->

## Queued studies after native 3DINO PEFT (R1)

> Artifact root: `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue`. R1 data path is `/network-volume/hungph/data/SAG_3D_DESS_v2_full/MRI_Numpy`; all supervised runs use validation-Accuracy checkpoint selection and test once.
> Test Macro AUC is the macro average of one-vs-rest class AUCs from the same test checkpoint as the reported Accuracy/QWK. Peak VRAM reports PyTorch allocated memory. For MoCo SSL, trainable params count the query encoder and projector; total params also include the frozen EMA key encoder and projector.

| Method | Target seeds | Completed seeds | Test Accuracy | Test QWK | Test Macro AUC | Trainable params | Total params | Peak VRAM allocated | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| ResNet18 + MoCo v2 self-supervised pretraining (100 epochs) | 42 | 42 | — | — | — | 33.816.512 | 67.633.024 | 6.13 GiB | DONE |
| ResNet18 MoCo + linear probe | 42 | 42 | 50.18% | 50.56% | 75.50% | 2.565 | — | 2.62 GiB | DONE |
| ResNet18 MoCo + partial fine-tuning (layer4 + head) | 42 | 42 | 61.37% | 73.97% | 84.97% | 24.911.365 | — | 2.80 GiB | DONE |
| ResNet18 MoCo + full fine-tuning | 42,43,44,45,46 | 42,43,44,45,46 | 66.70 ± 0.64% | 82.18 ± 0.75% | 89.47 ± 0.14% | 33.162.565 | — | 3.68 GiB | DONE |
| Native 3DINO + Convpass + DA-VPT B2 | 42,43,44,45,46 | 42,43,44,45,46 | 66.03 ± 0.63% | 81.32 ± 0.88% | 89.03 ± 0.24% | 2.083.333 | — | 7.41 GiB | DONE |
| Native 3DINO + LoRA + DA-VPT B2 | 42 | 42 | 64.85% | 79.33% | 88.34% | 521.221 | — | 7.38 GiB | DONE |
| Native 3DINO + Adaptformer + DA-VPT B2 | 42,43,44,45,46 | 42,43,44,45,46 | 65.86 ± 1.20% | 81.16 ± 1.45% | 88.97 ± 0.27% | 3.348.997 | — | 7.05 GiB | DONE |
| Native 3DINO + SSF + DA-VPT B2 | 42 | 42 | 62.84% | 77.49% | 86.85% | 672.773 | — | 13.29 GiB | DONE |
| Native 3DINO, no adapter + DA-VPT B2 | 42,43,44,45,46 | 42,43,44,45,46 | 59.43 ± 1.31% | 72.66 ± 1.15% | 84.77 ± 0.44% | 128.005 | — | 6.57 GiB | DONE |
| Native 3DINO + DenseBus weighted sum | 42,43,44,45,46 | 42,43,44,45,46 | 66.31 ± 0.73% | 81.23 ± 0.86% | 89.20 ± 0.33% | 2.796.757 | — | 7.43 GiB | DONE |
| Native 3DINO + DenseBus concat | 42,43,44,45,46 | 42,43,44,45,46 | 66.33 ± 0.56% | 81.20 ± 0.69% | 89.16 ± 0.17% | 3.385.429 | — | 7.71 GiB | DONE |
| Native 3DINO + DenseBus concat + DA-VPT B2 | 42,43,44,45,46 | 42,43,44,45,46 | 67.24 ± 0.40% | 82.07 ± 0.47% | 89.46 ± 0.26% | 3.508.309 | — | 7.82 GiB | DONE |
| Native 3DINO + test-selected DenseBus mix + DVPT | 42,43,44 | 42 | 67.91% | 83.56% | 89.68% | 4.495.949 | — | 10.83 GiB | PARTIAL (1/3) |

### Run artifact audit

`DONE` requires run metadata, a run manifest, a selected checkpoint and the expected completion artifacts. The 100-epoch MoCo pretraining row requires `encoder_q_only.pt`, `final.pt`, metadata and checkpoint hashes.

| Method | Seed | Output folder | Complete | Best validation Accuracy | Status |
|---|---:|---|---|---:|---|
| ResNet18 + MoCo v2 self-supervised pretraining (100 epochs) | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_ssl_seed42` | ✓ | — | DONE |
| ResNet18 MoCo + linear probe | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_linear_seed42` | ✓ | 0.4847 | DONE |
| ResNet18 MoCo + partial fine-tuning (layer4 + head) | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_partial_ft_seed42` | ✓ | 0.6098 | DONE |
| ResNet18 MoCo + full fine-tuning | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_full_ft_seed42` | ✓ | 0.6675 | DONE |
| ResNet18 MoCo + full fine-tuning | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_full_ft_seed43` | ✓ | 0.6724 | DONE |
| ResNet18 MoCo + full fine-tuning | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_full_ft_seed44` | ✓ | 0.6626 | DONE |
| ResNet18 MoCo + full fine-tuning | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_full_ft_seed45` | ✓ | 0.6663 | DONE |
| ResNet18 MoCo + full fine-tuning | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/resnet_moco/resnet18_moco_full_ft_seed46` | ✓ | 0.6650 | DONE |
| Native 3DINO + Convpass + DA-VPT B2 | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_convpass_davpt_b2_r1_seed42` | ✓ | 0.6552 | DONE |
| Native 3DINO + Convpass + DA-VPT B2 | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_convpass_davpt_b2_r1_seed43` | ✓ | 0.6552 | DONE |
| Native 3DINO + Convpass + DA-VPT B2 | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_convpass_davpt_b2_r1_seed44` | ✓ | 0.6552 | DONE |
| Native 3DINO + Convpass + DA-VPT B2 | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_convpass_davpt_b2_r1_seed45` | ✓ | 0.6577 | DONE |
| Native 3DINO + Convpass + DA-VPT B2 | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_convpass_davpt_b2_r1_seed46` | ✓ | 0.6528 | DONE |
| Native 3DINO + LoRA + DA-VPT B2 | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_lora_davpt_b2_r1_seed42` | ✓ | 0.6515 | DONE |
| Native 3DINO + Adaptformer + DA-VPT B2 | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_adaptformer_davpt_b2_r1_seed42` | ✓ | 0.6761 | DONE |
| Native 3DINO + Adaptformer + DA-VPT B2 | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_adaptformer_davpt_b2_r1_seed43` | ✓ | 0.6650 | DONE |
| Native 3DINO + Adaptformer + DA-VPT B2 | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_adaptformer_davpt_b2_r1_seed44` | ✓ | 0.6675 | DONE |
| Native 3DINO + Adaptformer + DA-VPT B2 | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_adaptformer_davpt_b2_r1_seed45` | ✓ | 0.6687 | DONE |
| Native 3DINO + Adaptformer + DA-VPT B2 | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_adaptformer_davpt_b2_r1_seed46` | ✓ | 0.6589 | DONE |
| Native 3DINO + SSF + DA-VPT B2 | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_ssf_davpt_b2_r1_seed42` | ✓ | 0.6196 | DONE |
| Native 3DINO, no adapter + DA-VPT B2 | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_no_adapter_davpt_b2_r1_seed42` | ✓ | 0.5951 | DONE |
| Native 3DINO, no adapter + DA-VPT B2 | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_no_adapter_davpt_b2_r1_seed43` | ✓ | 0.5963 | DONE |
| Native 3DINO, no adapter + DA-VPT B2 | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_no_adapter_davpt_b2_r1_seed44` | ✓ | 0.5828 | DONE |
| Native 3DINO, no adapter + DA-VPT B2 | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_no_adapter_davpt_b2_r1_seed45` | ✓ | 0.6147 | DONE |
| Native 3DINO, no adapter + DA-VPT B2 | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_no_adapter_davpt_b2_r1_seed46` | ✓ | 0.5939 | DONE |
| Native 3DINO + DenseBus weighted sum | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_weighted_sum_r1_seed42` | ✓ | 0.6601 | DONE |
| Native 3DINO + DenseBus weighted sum | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_weighted_sum_r1_seed43` | ✓ | 0.6589 | DONE |
| Native 3DINO + DenseBus weighted sum | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_weighted_sum_r1_seed44` | ✓ | 0.6528 | DONE |
| Native 3DINO + DenseBus weighted sum | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_weighted_sum_r1_seed45` | ✓ | 0.6613 | DONE |
| Native 3DINO + DenseBus weighted sum | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_weighted_sum_r1_seed46` | ✓ | 0.6552 | DONE |
| Native 3DINO + DenseBus concat | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_r1_seed42` | ✓ | 0.6699 | DONE |
| Native 3DINO + DenseBus concat | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_r1_seed43` | ✓ | 0.6699 | DONE |
| Native 3DINO + DenseBus concat | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_r1_seed44` | ✓ | 0.6638 | DONE |
| Native 3DINO + DenseBus concat | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_r1_seed45` | ✓ | 0.6540 | DONE |
| Native 3DINO + DenseBus concat | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_r1_seed46` | ✓ | 0.6552 | DONE |
| Native 3DINO + DenseBus concat + DA-VPT B2 | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_davpt_b2_r1_seed42` | ✓ | 0.6626 | DONE |
| Native 3DINO + DenseBus concat + DA-VPT B2 | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_davpt_b2_r1_seed43` | ✓ | 0.6736 | DONE |
| Native 3DINO + DenseBus concat + DA-VPT B2 | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_davpt_b2_r1_seed44` | ✓ | 0.6663 | DONE |
| Native 3DINO + DenseBus concat + DA-VPT B2 | 45 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_davpt_b2_r1_seed45` | ✓ | 0.6638 | DONE |
| Native 3DINO + DenseBus concat + DA-VPT B2 | 46 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_concat_davpt_b2_r1_seed46` | ✓ | 0.6650 | DONE |
| Native 3DINO + test-selected DenseBus mix + DVPT | 42 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_winner_dvpt_r1_seed42` | ✓ | 0.6724 | DONE |
| Native 3DINO + test-selected DenseBus mix + DVPT | 43 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_winner_dvpt_r1_seed43` | — | — | PENDING |
| Native 3DINO + test-selected DenseBus mix + DVPT | 44 | `/network-volume/hungph/EViKO/output/server_80gb_20261008/post_peft_queue/native_3dino/3dino_densebus_winner_dvpt_r1_seed44` | — | — | PENDING |

<!-- END POST PEFT R1 QUEUE RESULTS -->

<!-- BEGIN 3DINO IMAGE INSTANCE R1 RESULTS -->

## 3DINO image-dominant instance ablation (R1, seed 42)

> Tự động cập nhật: **2026-10-22 17:45:04 UTC** · Artifact root: /network-volume/EViKO/output/3dino_image_instance_r1_seed42 · Queue tuần tự: đã dừng.
> Checkpoint được chọn theo validation Accuracy. Val QWK lấy tại cùng epoch đạt Accuracy cao nhất; test chỉ đọc từ test_best_acc sau khi chọn checkpoint.
> Tiến độ: 0 đang train · 0 đang chờ · 9/9 đủ artifact · 0 cần theo dõi.

| Family | Run | Trạng thái / epoch | Best val Accuracy | Val QWK tại epoch đó | Test Accuracy | Test QWK | Test Macro AUC | Trainable params | Peak GPU allocated |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | DenseBus concat + hybrid vanilla DVPT | DONE | 66.50% | 80.37% | 68.03% | 82.34% | 89.87% | 4.495.949 | 10.80 GiB |
| A | DenseBus weighted-sum + hybrid vanilla DVPT | DONE | 67.36% | 80.43% | 68.22% | 82.93% | 89.82% | 3.907.277 | 10.52 GiB |
| B | 45 instances, mask, shared head | DONE | 59.14% | 69.93% | 59.90% | 72.24% | 85.67% | 417.923 | 10.96 GiB |
| B | 45 instances, no mask, shared head | DONE | 58.65% | 68.96% | 59.96% | 72.73% | 85.74% | 417.923 | 7.18 GiB |
| B | 45 instances, mask, CLS head | DONE | 60.12% | 71.82% | 59.47% | 73.05% | 85.50% | 419.975 | 10.94 GiB |
| B | 45 instances, no mask, CLS head | DONE | 60.12% | 72.07% | 59.90% | 73.00% | 85.46% | 419.975 | 7.17 GiB |
| C | 0 instances, mask, reduced shared head | DONE | 60.98% | 71.23% | 60.09% | 73.05% | 85.95% | 124.929 | 10.30 GiB |
| C | 0 instances, no mask, reduced shared head | DONE | 61.10% | 72.62% | 61.00% | 74.19% | 85.79% | 124.929 | 6.54 GiB |
| C | 0 instances, mask, CLS head | DONE | 60.00% | 71.09% | 60.27% | 73.04% | 85.20% | 128.005 | 10.30 GiB |

### Kiểm tra artifact từng run

DONE yêu cầu return code 0, manifest, metadata, best_acc.pt, test metrics, predictions, confusion matrix, per-class CSV và training curves.

| Run | Output folder | Manifest / meta | best_acc | Full test bundle | Return code |
|---|---|---|---|---|---:|
| DenseBus concat + hybrid vanilla DVPT | 3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |
| DenseBus weighted-sum + hybrid vanilla DVPT | 3dino_densebus_weightedsum_hybrid_dvpt_vanilla_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |
| 45 instances, mask, shared head | 3dino_no_adapter_davpt_b2_45inst_masked_sharedhead_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |
| 45 instances, no mask, shared head | 3dino_no_adapter_davpt_b2_45inst_nomask_sharedhead_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |
| 45 instances, mask, CLS head | 3dino_no_adapter_davpt_b2_45inst_masked_nohead_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |
| 45 instances, no mask, CLS head | 3dino_no_adapter_davpt_b2_45inst_nomask_nohead_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |
| 0 instances, mask, reduced shared head | 3dino_no_adapter_davpt_b2_0inst_masked_reducedhead_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |
| 0 instances, no mask, reduced shared head | 3dino_no_adapter_davpt_b2_0inst_nomask_reducedhead_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |
| 0 instances, mask, CLS head | 3dino_no_adapter_davpt_b2_0inst_masked_nohead_r1_seed42 | ✓ / ✓ | ✓ | ✓ | 0 |

<!-- END 3DINO IMAGE INSTANCE R1 RESULTS -->

<!-- BEGIN 3DINO DENSEBUS FOLLOW-UP R1 LIVE RESULTS -->
## DenseBus × image-dominant follow-up (R1)

> Cập nhật: **2026-10-24 11:55:41 ICT** · Queue controller: **STOPPED** · 10/10 hoàn tất.
> Test metrics, trainable parameters và peak VRAM allocated được lấy từ artifact của từng run. SD là độ lệch chuẩn mẫu.

### Kết quả từng run

| Bước | Seed | Run | Trạng thái | Accuracy | QWK | Macro AUC | Macro F1 | Trainable params | Peak VRAM allocated |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 42 | `3dino_densebus_weightedsum_davpt_b2_0inst_nomask_reducedhead_winner_r1_seed42` | DONE | 62.90% | 0.7663 | 87.44% | 53.17% | 2,916,561 | 7.51 GB |
| 2 | 42 | `3dino_densebus_weightedsum_davpt_b2_0inst_masked_clshead_second_winner_r1_seed42` | DONE | 66.93% | 0.8128 | 89.22% | 60.50% | 2,919,637 | 11.26 GB |
| 3 | 43 | `3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed43` | DONE | 67.36% | 0.8222 | 89.51% | 62.30% | 3,907,277 | 10.52 GB |
| 3 | 44 | `3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed44` | DONE | 66.87% | 0.8205 | 89.47% | 59.96% | 3,907,277 | 10.52 GB |
| 3 | 45 | `3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed45` | DONE | 66.87% | 0.8148 | 89.58% | 60.05% | 3,907,277 | 10.52 GB |
| 3 | 46 | `3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed46` | DONE | 66.69% | 0.8165 | 89.64% | 60.75% | 3,907,277 | 10.52 GB |
| 4 | 43 | `3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed43` | DONE | 67.24% | 0.8252 | 89.58% | 62.19% | 4,495,949 | 10.79 GB |
| 4 | 44 | `3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed44` | DONE | 66.75% | 0.8149 | 89.28% | 61.06% | 4,495,949 | 10.79 GB |
| 4 | 45 | `3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed45` | DONE | 67.05% | 0.8273 | 89.78% | 62.04% | 4,495,949 | 10.79 GB |
| 4 | 46 | `3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed46` | DONE | 67.54% | 0.8228 | 89.38% | 62.00% | 4,495,949 | 10.79 GB |
| 5 | 42 | `3dino_dual_adapter_no_densebus_r1_seed42` — 3DINO + pre conv-channel + post conv-spatial adapters; no DenseBus or prompts | DONE | 67.67% | 0.8188 | 89.59% | 63.82% | 2,795,605 | 7.39 GB |
| 5 | 42 | `3dino_pre_adapter_vanilla_dvpt_no_densebus_r1_seed42` — 3DINO + pre conv-channel adapter + vanilla DVPT (50 prompts); no post adapter or DenseBus | DONE | 66.63% | 0.8178 | 89.40% | 61.51% | 2,505,725 | 10.04 GB |
| 5 | 42 | `3dino_dual_pre_adapter_densebus_concat_r1_seed42` — 3DINO + parallel pre conv-channel and relocated post conv-spatial adapters; private concat histories; no adapter at old post site | DONE | 66.26% | 0.8134 | 89.36% | 60.60% | 3,385,429 | 7.65 GB |

### Mean ± SD mẫu theo cấu hình, seed 42–46

> Các giá trị được cập nhật tăng dần; `n/5` cho biết số seed đã có artifact test hoặc số lần đo tài nguyên. Accuracy, AUC và F1 dùng percentage points cho SD.

| Cấu hình | Seed đã có | Test Accuracy | Test QWK | Test Macro AUC | Test Macro F1 | Trainable params | Peak allocated VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| DenseBus weighted-sum + hybrid vanilla DVPT | 42, 43, 44, 45, 46 (5/5) | 67.20 ± 0.62 pp | 0.8207 ± 0.0057 | 89.61 ± 0.14 pp | 61.16 ± 1.28 pp | 3,907,277 (n=5/5) | 10.52 ± 0.00 GB (n=5/5) |
| DenseBus concat + hybrid vanilla DVPT | 42, 43, 44, 45, 46 (5/5) | 67.32 ± 0.49 pp | 0.8227 ± 0.0047 | 89.58 ± 0.25 pp | 61.89 ± 0.47 pp | 4,495,949 (n=5/5) | 10.79 ± 0.00 GB (n=5/5) |

Output: `/network-volume/EViKO/output/3dino_image_densebus_followup_r1`
<!-- END 3DINO DENSEBUS FOLLOW-UP R1 LIVE RESULTS -->

<!-- BEGIN 20GB VITL SWIN CAMPAIGN RESULTS -->
## 20GB Native 3DINO / ViT-L campaign (R1)

> Updated: **2026-11-03 17:15:42 UTC** · Queue: **STOPPED** · Done 21/21 · Running 0 · Queued 0 · Blocked 0 · Failed 0.
> Admission blockers: none. Metrics use the validation-Accuracy-selected checkpoint.

| Run family | Run ID | Seed | Status | Epoch | Best val Accuracy | Test Accuracy | Test QWK | Macro AUC | Trainable params | Peak GPU allocated |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Native 3DINO, no DenseBus + DA-VPT B2 | `3dino_no_densebus_davpt_b2_r1_seed42` | 42 | DONE | 30 | 66.87% | 66.81% | 0.820 | 89.57% | 2,918,485 | 7.51 GB |
| Native 3DINO, no DenseBus + DA-VPT B2 | `3dino_no_densebus_davpt_b2_r1_seed43` | 43 | DONE | 25 | 65.15% | 64.98% | 0.801 | 88.07% | 2,918,485 | 7.51 GB |
| Native 3DINO, no DenseBus + DA-VPT B2 | `3dino_no_densebus_davpt_b2_r1_seed44` | 44 | DONE | 30 | 66.99% | 67.60% | 0.831 | 89.50% | 2,918,485 | 7.51 GB |
| Native 3DINO, no DenseBus + DA-VPT B2 | `3dino_no_densebus_davpt_b2_r1_seed45` | 45 | DONE | 30 | 64.66% | 67.11% | 0.819 | 89.42% | 2,918,485 | 7.51 GB |
| Native 3DINO, no DenseBus + DA-VPT B2 | `3dino_no_densebus_davpt_b2_r1_seed46` | 46 | DONE | 30 | 65.89% | 67.54% | 0.825 | 89.52% | 2,918,485 | 7.51 GB |
| Native 3DINO, DenseBus concat + DA-VPT A1 | `3dino_densebus_concat_davpt_a1_r1_seed42` | 42 | DONE | 30 | 65.77% | 66.81% | 0.809 | 89.20% | 3,508,309 | 7.78 GB |
| Native 3DINO, DenseBus concat + DA-VPT A1 | `3dino_densebus_concat_davpt_a1_r1_seed43` | 43 | DONE | 30 | 66.13% | 66.01% | 0.814 | 88.95% | 3,508,309 | 7.78 GB |
| Native 3DINO, DenseBus concat + DA-VPT A1 | `3dino_densebus_concat_davpt_a1_r1_seed44` | 44 | DONE | 30 | 67.12% | 66.93% | 0.808 | 89.15% | 3,508,309 | 7.78 GB |
| Native 3DINO, DenseBus concat + DA-VPT A1 | `3dino_densebus_concat_davpt_a1_r1_seed45` | 45 | DONE | 30 | 67.12% | 66.75% | 0.818 | 89.70% | 3,508,309 | 7.78 GB |
| Native 3DINO, DenseBus concat + DA-VPT A1 | `3dino_densebus_concat_davpt_a1_r1_seed46` | 46 | DONE | 30 | 65.40% | 65.22% | 0.811 | 89.21% | 3,508,309 | 7.78 GB |
| Native 3DINO, DenseBus weighted-sum + DA-VPT A1 | `3dino_densebus_weighted_sum_davpt_a1_r1_seed42` | 42 | DONE | 30 | 67.61% | 67.11% | 0.817 | 89.18% | 2,919,637 | 7.51 GB |
| Native 3DINO, DenseBus weighted-sum + DA-VPT A1 | `3dino_densebus_weighted_sum_davpt_a1_r1_seed43` | 43 | DONE | 30 | 66.26% | 66.93% | 0.813 | 89.08% | 2,919,637 | 7.51 GB |
| Native 3DINO, DenseBus weighted-sum + DA-VPT A1 | `3dino_densebus_weighted_sum_davpt_a1_r1_seed44` | 44 | DONE | 30 | 66.13% | 67.18% | 0.815 | 89.30% | 2,919,637 | 7.51 GB |
| Native 3DINO, DenseBus weighted-sum + DA-VPT A1 | `3dino_densebus_weighted_sum_davpt_a1_r1_seed45` | 45 | DONE | 25 | 64.05% | 65.04% | 0.780 | 88.43% | 2,919,637 | 7.51 GB |
| Native 3DINO, DenseBus weighted-sum + DA-VPT A1 | `3dino_densebus_weighted_sum_davpt_a1_r1_seed46` | 46 | DONE | 30 | 66.75% | 67.11% | 0.821 | 89.38% | 2,919,637 | 7.51 GB |
| ImageNet ViT-L, DenseBus concat | `vitl_densebus_concat_r1_seed42` | 42 | DONE | 30 | 65.77% | 66.44% | 0.816 | 88.90% | 3,385,429 | 7.70 GB |
| ImageNet ViT-L, DenseBus concat + DA-VPT B2 | `vitl_densebus_concat_davpt_b2_r1_seed42` | 42 | DONE | 30 | 66.38% | 66.93% | 0.823 | 89.16% | 3,508,309 | 8.54 GB |
| ImageNet ViT-L, DenseBus concat + vanilla DVPT | `vitl_densebus_concat_dvpt_vanilla_r1_seed42` | 42 | DONE | 30 | 65.64% | 67.30% | 0.823 | 88.99% | 4,495,973 | 10.01 GB |
| ImageNet ViT-L, DenseBus weighted-sum | `vitl_densebus_weighted_sum_r1_seed42` | 42 | DONE | 30 | 66.01% | 65.71% | 0.815 | 88.71% | 2,796,757 | 7.43 GB |
| ImageNet ViT-L, DenseBus weighted-sum + DA-VPT B2 | `vitl_densebus_weighted_sum_davpt_b2_r1_seed42` | 42 | DONE | 30 | 65.89% | 65.04% | 0.786 | 88.75% | 2,919,637 | 8.27 GB |
| ImageNet ViT-L, DenseBus weighted-sum + vanilla DVPT | `vitl_densebus_weighted_sum_dvpt_vanilla_r1_seed42` | 42 | DONE | 30 | 66.50% | 65.71% | 0.812 | 88.81% | 3,907,301 | 9.73 GB |

### Multi-seed mean ± sample SD

> Metrics are the arithmetic mean ± sample standard deviation across seeds with test metrics. Accuracy, AUC and F1 SDs are in percentage points (pp); QWK is in its native scale. Weighted F1 is support-weighted within each seed. Parameter counts come from `meta.json`; a single completed seed has no estimable SD.

| Run family | Seeds with test metrics | Test Accuracy (mean ± SD) | Test QWK (mean ± SD) | Macro AUC (mean ± SD) | Macro F1 (mean ± SD) | Weighted F1 (mean ± SD) | Trainable params |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native 3DINO, no DenseBus + DA-VPT B2 | 5/5 | 66.81 ± 1.08 pp | 0.819 ± 0.011 | 89.21 ± 0.64 pp | 61.51 ± 1.67 pp | 64.16 ± 1.32 pp | 2,918,485 |
| Native 3DINO, DenseBus concat + DA-VPT A1 | 5/5 | 66.34 ± 0.72 pp | 0.812 ± 0.004 | 89.24 ± 0.27 pp | 60.46 ± 1.47 pp | 62.72 ± 1.07 pp | 3,508,309 |
| Native 3DINO, DenseBus weighted-sum + DA-VPT A1 | 5/5 | 66.67 ± 0.92 pp | 0.809 ± 0.017 | 89.08 ± 0.38 pp | 59.84 ± 3.42 pp | 62.58 ± 2.69 pp | 2,919,637 |

Artifact root: `/network-volume/evk/output/20gb_vitl_swin_20261030`. Initial queue log: `/network-volume/evk/output/20gb_vitl_swin_20261030/campaign.master.stdout.log`. A1 continuation log: `/network-volume/evk/output/20gb_vitl_swin_20261030/a1_multiseed.master.stdout.log`.
<!-- END 20GB VITL SWIN CAMPAIGN RESULTS -->

<!-- BEGIN LOCAL ENSEMBLE META RESULTS -->
## Local ensemble meta results (2026-11-08)

Two matched R1 candidate families were evaluated with seeds 42-46: DenseNet121
MoCo full fine-tuning and 3DINO DenseBus weighted sum + DA-VPT B2_c050. The
method list, hyperparameters, and Top-5 shortlist were fixed from the seed-42
validation grouped-CV ranking. Each learned recipe was fit on the full
validation predictions from its matching model seed, then evaluated on that
seed's test predictions. Values below are test mean +/- sample SD across five
seeds; SD is seed-to-seed variability, not a patient-level confidence
interval.

| Method | Accuracy (%) | QWK (%) | Macro F1 (%) | Macro AUC (%) |
|---|---:|---:|---:|---:|
| DenseNet alone | 66.97 +/- 0.57 | 82.59 +/- 0.62 | 60.80 +/- 1.50 | 89.56 +/- 0.37 |
| 3DINO Ours alone | 67.15 +/- 0.57 | 81.74 +/- 0.40 | 61.56 +/- 0.99 | 89.22 +/- 0.33 |
| Hard vote | 67.80 +/- 0.45 | 82.70 +/- 0.64 | 61.21 +/- 0.53 | 80.19 +/- 0.64 |
| Soft mean | 67.74 +/- 0.47 | 82.80 +/- 0.60 | 61.46 +/- 0.58 | 89.99 +/- 0.36 |
| Soft median | 67.74 +/- 0.47 | 82.80 +/- 0.60 | 61.46 +/- 0.58 | 89.99 +/- 0.36 |
| Weighted soft, refit per seed | 67.49 +/- 0.67 | 82.71 +/- 0.71 | 61.43 +/- 1.30 | 89.87 +/- 0.34 |
| Weighted soft per class, post-hoc | 67.56 +/- 0.46 | 82.77 +/- 0.70 | 61.49 +/- 1.23 | 89.87 +/- 0.31 |
| Logistic stacking | 67.26 +/- 0.28 | 81.15 +/- 0.35 | 54.87 +/- 1.03 | 90.09 +/- 0.21 |
| MLP, hidden size 4, alpha 1 | 68.07 +/- 0.24 | 82.31 +/- 0.45 | 58.79 +/- 0.76 | 90.09 +/- 0.22 |
| MLP, hidden size 8, alpha 10 | 67.54 +/- 0.45 | 81.50 +/- 0.53 | 56.94 +/- 1.19 | 90.12 +/- 0.22 |
| Decision Tree, depth 2, leaf size 20 | 65.21 +/- 1.15 | 79.52 +/- 0.91 | 42.40 +/- 1.44 | 84.10 +/- 0.86 |
| Random Forest, 64 trees, depth 3, leaf size 10 | 66.86 +/- 0.84 | 82.48 +/- 0.60 | 61.04 +/- 2.02 | 89.48 +/- 0.21 |
| Extra Trees, 64 trees, depth 3, leaf size 10 | 67.68 +/- 0.46 | 81.83 +/- 0.63 | 57.80 +/- 1.35 | 89.95 +/- 0.25 |
| HistGradientBoosting, 40 iterations, depth 2 | 67.51 +/- 0.44 | 82.90 +/- 0.39 | 62.17 +/- 0.90 | 89.86 +/- 0.22 |

The scalar weighted-soft DenseNet / 3DINO weights by seed were `0.816974/0.183026`,
`0.764286/0.235714`, `0.746585/0.253415`, `0.830718/0.169282`, and
`0.743034/0.256966` for seeds 42 through 46, respectively. The four-unit MLP
has the highest observed Accuracy in this predeclared evaluation; it was
already in the validation-selected Top 5 at rank 4, so test results did not
select it.

The post-hoc weighted-soft-per-class method fits one DenseNet coefficient for
each class (KL0 through KL4); the 3DINO coefficient is its complement:

| Seed | KL0 | KL1 | KL2 | KL3 | KL4 |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.863222 | 1.000000 | 0.851169 | 0.369144 | 0.691889 |
| 43 | 1.000000 | 0.897136 | 0.607055 | 0.302718 | 1.000000 |
| 44 | 0.893107 | 1.000000 | 0.743008 | 0.088110 | 1.000000 |
| 45 | 1.000000 | 0.994375 | 0.748065 | 0.489076 | 0.528772 |
| 46 | 0.932589 | 0.556377 | 0.645783 | 0.521547 | 1.000000 |

This extra method was proposed after the earlier methods' test results had
been inspected. Its test result is exploratory, it was not added to the
validation-selected Top 5, and it must not be used as confirmatory evidence.
Several per-class coefficients reach 0 or 1; with only 27 KL4 validation
volumes, class-specific fitting may overfit. The corrected CPU run and its
repeated grouped-CV results are under
`output/local_ensemble_weighted_soft_per_class_20261108_v2/`. The first
float32-objective attempt is marked invalid in its run manifest and is not
included here.

The component predictions were reused from the earlier GPU inference cache;
the per-seed sklearn meta-learner fits ran on CPU. Checkpoint selection used
validation Accuracy before this ensemble analysis, so results are conditional
on those checkpoint choices. Test labels were not used to fit recipes or
select methods.

Full ensemble protocol and interpretation: `docs/now/ENSEMBLE_FULLFT_PEFT_OURS_PROTOCOL_20261107.md`, Sections 15-16. Main per-seed-refit results are under `output/local_ensemble_two_candidate_5seed_meta_per_seed_refit_20261108/`; class-wise results are under `output/local_ensemble_weighted_soft_per_class_20261108_v2/`.
<!-- END LOCAL ENSEMBLE META RESULTS -->

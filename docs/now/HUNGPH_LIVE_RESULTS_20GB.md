# Tiến độ thực nghiệm migration 20GB trên server hiện tại

> Tự động cập nhật: **2026-10-01 03:21:17 UTC** · Protocol: physical B8, eval B4, BF16 AMP, train NW4, eval NW2, seed theo từng dòng.
> Các seed khác nhau của cùng model được gộp thành một dòng; metric là mean ± SD mẫu trên các seed đã hoàn tất.
> Đây là bảng canonical duy nhất cho migration 20GB; mỗi lần refresh sẽ ghi đè snapshot cũ. Artifact train/checkpoint không bị ghi đè.

**Tổng quan:** ✅ 13 nhóm có đủ test artifacts · ⚠️ 1 nhóm dừng train thủ công · 🔄 0 đang chạy · ❌ 0 lỗi · ⏳ 11 chờ.

## Bảng 1 — Best validation Accuracy (`best_acc.pt`)

| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU ↓ | Input pipeline in meta | Status | Full artifacts |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| Full Fine-tuning | **ResNet18 (2015)** | 42 | 1/1 | 64.79 % | 81.07 % | 88.48 % | 33.162.565 | 126.52 MB | 3.68 GB | unspecified | ✅ DONE | 1/1 FULL |
| Full Fine-tuning | **DenseNet121 scratch + ijepa_r1** | 42/43/44/45/46 | 5/5 | **67.44 ± 0.82 %** | 82.17 ± 0.66 % | **89.51 ± 0.39 %** | 11.247.749 | 43.02 MB | 10.94 GB | ijepa_r1 | ✅ DONE | 5/5 FULL |
| SSL transfer | DenseNet121 MoCo v2 + linear probe R1 | 42 | 1/1 | 50.92 % | 54.77 % | 76.38 % | 5.125 | 0.02 MB | 1.66 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| SSL transfer | DenseNet121 MoCo v2 E100 + partial fine-tuning R1 | 42 | 1/1 | 58.99 % | 70.93 % | 83.71 % | 3.344.901 | 12.79 MB | 1.69 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| SSL transfer | DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 42/43 | 1/2 | 66.32 % | **82.28 %** | 89.48 % | 11.247.749 | 43.03 MB | 10.94 GB | ijepa_r1 | ⏳ PARTIAL (1/2) | 1/2 FULL |
| Ours | I-JEPA linear probe | 42 | 1/1 | 55.50 % | 63.21 % | 82.06 % | 3.845 | 0.02 MB | 0.98 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA + DenseBus Concat | 42/43/44 | 2/3 | 63.69 ± 2.51 % | 77.58 ± 1.80 % | 86.80 ± 1.39 % | 1.245.485 | 4.82 MB | 2.82 GB | ijepa_r1 | ⏳ PARTIAL (2/3) | 2/3 FULL |
| Ours | **I-JEPA + DenseBus Weighted Sum** | 42/43/44 | 1/3 | 64.98 % | 78.88 % | 87.71 % | 1.098.317 | 4.26 MB | 2.76 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | I-JEPA + DenseBus Concat + DA-VPT B2_c050 | 42 | 1/1 | 65.65 % | 79.50 % | 87.86 % | 1.291.565 | 5.00 MB | 2.90 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA no-adapter + DA-VPT B2_c050 | 42 | 1/1 | 60.94 % | 73.42 % | 85.04 % | 49.925 | 0.19 MB | 2.45 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | **3DINO + DenseBus Weighted Sum (legacy pipeline)** | 42/43/44/45/46 | 1/5 | 64.98 % | 81.51 % | 88.69 % | 2.796.757 | 10.81 MB | 7.39 GB | legacy_torchio | ⏳ PARTIAL (1/5) | 1/5 FULL |
| Ours | **3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline)** | 42/43/44 | 0/3 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/3 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1 | 42/43 | 2/2 | 66.72 ± 1.43 % | 81.47 ± 0.31 % | 89.30 ± 0.23 % | 2.870.485 | 11.09 MB | 7.55 GB | ijepa_r1 | ✅ DONE | 2/2 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 42/43/44 | 2/3 | 67.08 ± 0.73 % | 81.68 ± 0.46 % | 89.11 ± 0.53 % | 2.919.637 | 11.28 MB | 7.51 GB | ijepa_r1 | ⏸️ USER STOPPED AFTER E14; PARTIAL (2/3) | 2/3 FULL |
| Optional control | 3DINO + DenseBus Weighted Sum R1 | 42/43/44 | 1/3 | 66.87 % | 82.09 % | 89.28 % | 2.796.757 | 10.81 MB | 7.39 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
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
| SSL transfer | DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 42/43 | 1/2 | 66.69 % | 82.95 % | **89.45 %** | 11.247.749 | 43.03 MB | 10.94 GB | ijepa_r1 | ⏳ PARTIAL (1/2) | 1/2 FULL |
| Ours | I-JEPA linear probe | 42 | 1/1 | 56.17 % | 63.90 % | 81.95 % | 3.845 | 0.02 MB | 0.98 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA + DenseBus Concat | 42/43/44 | 2/3 | 64.55 ± 1.30 % | 79.30 ± 0.63 % | 87.31 ± 0.67 % | 1.245.485 | 4.82 MB | 2.82 GB | ijepa_r1 | ⏳ PARTIAL (2/3) | 2/3 FULL |
| Ours | **I-JEPA + DenseBus Weighted Sum** | 42/43/44 | 1/3 | 64.98 % | 78.88 % | 87.71 % | 1.098.317 | 4.26 MB | 2.76 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
| Ours | I-JEPA + DenseBus Concat + DA-VPT B2_c050 | 42 | 1/1 | 65.65 % | 79.50 % | 87.86 % | 1.291.565 | 5.00 MB | 2.90 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | I-JEPA no-adapter + DA-VPT B2_c050 | 42 | 1/1 | 60.94 % | 73.42 % | 85.04 % | 49.925 | 0.19 MB | 2.45 GB | ijepa_r1 | ✅ DONE | 1/1 FULL |
| Ours | **3DINO + DenseBus Weighted Sum (legacy pipeline)** | 42/43/44/45/46 | 1/5 | 66.69 % | **83.08 %** | 89.08 % | 2.796.757 | 10.81 MB | 7.39 GB | legacy_torchio | ⏳ PARTIAL (1/5) | 1/5 FULL |
| Ours | **3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline)** | 42/43/44 | 0/3 | — | — | — | — | — | — | unspecified | ⏳ PENDING | 0/3 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1 | 42/43 | 2/2 | 65.92 ± 2.38 % | 82.25 ± 1.39 % | 89.12 ± 0.35 % | 2.870.485 | 11.09 MB | 7.55 GB | ijepa_r1 | ✅ DONE | 2/2 FULL |
| Ours | 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 42/43/44 | 2/3 | 65.13 ± 2.64 % | 82.16 ± 0.34 % | 88.97 ± 0.61 % | 2.919.637 | 11.28 MB | 7.51 GB | ijepa_r1 | ⏸️ USER STOPPED AFTER E14; PARTIAL (2/3) | 2/3 FULL |
| Optional control | 3DINO + DenseBus Weighted Sum R1 | 42/43/44 | 1/3 | 66.87 % | 82.09 % | 89.28 % | 2.796.757 | 10.81 MB | 7.39 GB | ijepa_r1 | ⏳ PARTIAL (1/3) | 1/3 FULL |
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
| ResNet18 (2015) | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/resnet18_seed42` | `unspecified` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 scratch + ijepa_r1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 scratch + ijepa_r1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed43` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 scratch + ijepa_r1 | 44 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed44` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 scratch + ijepa_r1 | 45 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed45` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 scratch + ijepa_r1 | 46 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet121_r1_seed46` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 MoCo v2 + linear probe R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_linear_probe_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 MoCo v2 E100 + partial fine-tuning R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_partial_finetune_e100_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| DenseNet121 MoCo v2 E100 + full fine-tuning R1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed43` | `unspecified` | PENDING | — | — | — | — |
| I-JEPA linear probe | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_linear_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| I-JEPA + DenseBus Concat | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_concat_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| I-JEPA + DenseBus Concat | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_concat_seed43` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| I-JEPA + DenseBus Concat | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_concat_seed44` | `unspecified` | PENDING | — | — | — | — |
| I-JEPA + DenseBus Weighted Sum | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_weighted_sum_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| I-JEPA + DenseBus Weighted Sum | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_weighted_sum_seed43` | `unspecified` | PENDING | — | — | — | — |
| I-JEPA + DenseBus Weighted Sum | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_weighted_sum_seed44` | `unspecified` | PENDING | — | — | — | — |
| I-JEPA + DenseBus Concat + DA-VPT B2_c050 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_densebus_concat_davpt_b2_c050_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| I-JEPA no-adapter + DA-VPT B2_c050 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/ijepa_no_adapter_davpt_b2_c050_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed42` | `legacy_torchio` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed43` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed44` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 45 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed45` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum (legacy pipeline) | 46 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_seed46` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline) | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_seed42` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline) | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_seed43` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline) | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_seed44` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed43` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_winner_davpt_b2_c050_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed43` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1 | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_b2_c050_r1_seed44` | `unspecified` | USER STOPPED AFTER E14; NOT TESTED | — | — | — | — |
| 3DINO + DenseBus Weighted Sum R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO + DenseBus Weighted Sum R1 | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_r1_seed43` | `unspecified` | PENDING | — | — | — | — |
| 3DINO + DenseBus Weighted Sum R1 | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_r1_seed44` | `unspecified` | PENDING | — | — | — | — |
| ConvPass (2022) | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/convpass_seed42` | `unspecified` | PENDING | — | — | — | — |
| ViT-LoRA (2023) | 42 | `/network-volume/evk/output/migration_20gb_20260917/baselines/lora_seed42` | `unspecified` | PENDING | — | — | — | — |
| Old / EViKO-v3 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/old_eviko_v3_seed42` | `unspecified` | PENDING | — | — | — | — |
| New / DenseTransformer | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/new_densetransformer_seed42` | `unspecified` | PENDING | — | — | — | — |
| New / DenseTransformer | 43 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/new_densetransformer_seed43` | `unspecified` | PENDING | — | — | — | — |
| New / DenseTransformer | 44 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/new_densetransformer_seed44` | `unspecified` | PENDING | — | — | — | — |
| 3DINO linear probe R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_linear_probe_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO no-adapter + DA-VPT B2_c050 R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_davpt_b2_c050_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO no-adapter + Generator/Lite-GRU R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_generator_litegru_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT; TRAIN STOPPED BY USER AFTER E29 | — | — | — | ✓ |
| 3DINO no-adapter + ViaPT C3 + B2-style ML R1 | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_viapt_c3_ml_b2_c050_r1_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |
| 3DINO + DenseBus Concat | 42 | `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_concat_seed42` | `ijepa_r1` | TEST METRICS PRESENT | — | — | — | ✓ |

## Ghi chú

- `Done` là số seed đã có `test_evaluation/test_metrics.json` trên tổng số seed khai báo; xem `Run-folder audit` để biết folder, pipeline và checkpoint thực tế.
- `FULL` yêu cầu test metrics, confusion matrix, per-class CSV và predictions của checkpoint tương ứng.
- Các cột `best_acc`, `best_kappa` và `last` chỉ phản ánh checkpoint đã tải về máy hiện tại; thiếu chúng không có nghĩa run chưa được chạy nếu test metrics đã có.
- Accuracy/Kappa/AUC là mean ± SD mẫu trên seed đã hoàn tất; một seed thì SD để `—`.
- Không dùng test metric để chọn checkpoint.
- Nguồn baseline: `/network-volume/evk/output/migration_20gb_20260917/baselines/`; nguồn queue R1/legacy hiện tại: `/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/`.

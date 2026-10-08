# Kết quả 3DINO DA-VPT — seed 42

> Snapshot tạo lúc **2026-10-07 07:51 +07** từ artifact trong `output/`. Đây là bảng tổng hợp; watcher live tiếp tục cập nhật `HUNGPH_LIVE_RESULTS_20GB.md` riêng.

## Phạm vi và cách đọc

- Tìm thấy **12 run** có `model_name=densetransformer_3dino`, `prompt_mode=davpt`, seed 42 và test metrics. Trong đó **10** run dùng `v3_legacy_exact` + DenseBus `weighted_sum`; **2** là ablation không adapter.
- Chỉ hiển thị metric test của checkpoint `best_acc.pt`, được chọn theo validation Accuracy. Nếu `test_metrics.json` có thêm `test_best_kappa`, nhánh đó không dùng để xếp so sánh chính ở đây.
- Mỗi cấu hình chỉ có một seed (42), và các hàng là cấu hình khác nhau; vì vậy không tính mean ± SD/SE gộp giữa chúng.
- `COMPLETE` trong bảng nghĩa là provenance hiện có `source_manifest_sha256`, `configuration` và hash của required artifacts. Một số run tham chiếu chỉ có provenance rút gọn hoặc không có provenance; metric vẫn đọc được nhưng không xem độ truy xuất artifact tương đương queue hiện tại.

## DenseBus weighted-sum DA-VPT

| Run | Cấu hình | Trạng thái provenance | Val Acc | Test Acc | QWK | MAE | RMSE | ±1 Acc | AUC macro | F1 macro | ECE | Epoch | Params | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 raw M5 | M5/5; ML off; L=1; task-grad on; head off | COMPLETE | 68.22% | 66.81% | 0.8226 | 0.3924 | 0.7166 | 93.95% | 0.8933 | 0.6146 | 0.0482 | 30 | 2,919,637 | 7.51 GB |
| B1 c=.025 | M5/5; ML on (β=λ=0.025); L=1; task-grad on; head off | COMPLETE | 66.63% | 66.69% | 0.8153 | 0.4040 | 0.7388 | 92.91% | 0.8919 | 0.6151 | 0.0468 | 30 | 2,919,637 | 7.51 GB |
| B2 c=.050 (reference) | M5/5; ML on (β=λ=0.05); L=1; task-grad on; head off | LEGACY ARTIFACTS; provenance absent | 66.26% | 67.60% | 0.8200 | 0.3949 | 0.7326 | 92.91% | 0.8948 | 0.6249 | 0.0533 | 30 | 2,919,637 | 7.51 GB |
| B3 c=.075 | M5/5; ML on (β=λ=0.075); L=1; task-grad on; head off | COMPLETE | 66.38% | 66.26% | 0.8047 | 0.4144 | 0.7540 | 92.30% | 0.8887 | 0.5861 | 0.0378 | 30 | 2,919,637 | 7.51 GB |
| D1 head on | M5/5; ML on (β=λ=0.05); L=1; task-grad on; head on | COMPLETE | 67.36% | 67.30% | 0.8196 | 0.3967 | 0.7330 | 93.09% | 0.8934 | 0.6245 | 0.0586 | 30 | 2,919,637 | 7.51 GB |
| E1 ML last 3 (reference) | M5/5; ML on (β=λ=0.05); L=3; task-grad on; head off | LEGACY ARTIFACTS; provenance absent | 66.99% | 67.24% | 0.8225 | 0.3961 | 0.7301 | 93.15% | 0.8953 | 0.6215 | 0.0481 | 30 | 2,919,637 | 7.55 GB |
| E2 ML last 6 | M5/5; ML on (β=λ=0.05); L=6; task-grad on; head off | COMPLETE | 66.13% | 66.69% | 0.8186 | 0.4046 | 0.7401 | 92.85% | 0.8921 | 0.6079 | 0.0618 | 30 | 2,919,637 | 7.66 GB |
| E3 ML last 9 | M5/5; ML on (β=λ=0.05); L=9; task-grad on; head off | COMPLETE | 66.87% | 67.24% | 0.8235 | 0.3906 | 0.7187 | 93.70% | 0.8964 | 0.6349 | 0.0612 | 30 | 2,919,637 | 7.77 GB |
| F1 M3 c=.050 | M3/3; ML on (β=λ=0.05); L=1; task-grad on; head off | COMPLETE | 66.50% | 67.97% | 0.8204 | 0.3924 | 0.7326 | 92.79% | 0.8940 | 0.6307 | 0.0546 | 30 | 2,870,485 | 7.50 GB |
| G2 joint c=.050 | M3/3; ML on (β=λ=0.05); L=3; task-grad on; head on | LIMITED: no required artifact hashes | 67.36% | 67.73% | 0.8170 | 0.3973 | 0.7392 | 92.54% | 0.8947 | 0.6238 | 0.0516 | 30 | 2,870,485 | 7.55 GB |

## Ablation không adapter

| Run | Cấu hình | Trạng thái provenance | Val Acc | Test Acc | QWK | MAE | RMSE | ±1 Acc | AUC macro | F1 macro | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No-adapter DA-VPT B2 | M5/5; ML on (β=λ=0.05); L=1; task-grad on; head off | LIMITED: no required artifact hashes | 60.00% | 60.02% | 0.7388 | 0.5183 | 0.8748 | 88.63% | 0.8561 | 0.4815 | 0.0518 |
| No-adapter ViaPT C3 + ML | M5/2; ML on (β=λ=0.05); L=1; task-grad on; head off | LIMITED: no required artifact hashes | 56.32% | 56.30% | 0.6497 | 0.6112 | 1.0006 | 84.66% | 0.8224 | 0.4301 | 0.0321 |

## Per-class AUC và F1

Mỗi ô ghi theo thứ tự KL0 / KL1 / KL2 / KL3 / KL4. Giá trị từ bundle test cùng checkpoint `best_acc.pt`.

| Run | AUC KL0 / KL1 / KL2 / KL3 / KL4 | F1 KL0 / KL1 / KL2 / KL3 / KL4 |
|---|---|---|
| A1 raw M5 | 0.908 / 0.743 / 0.861 / 0.963 / 0.991 | 0.796 / 0.282 / 0.644 / 0.706 / 0.645 |
| B1 c=.025 | 0.908 / 0.737 / 0.862 / 0.961 / 0.991 | 0.785 / 0.244 / 0.649 / 0.706 / 0.692 |
| B2 c=.050 (reference) | 0.909 / 0.746 / 0.864 / 0.964 / 0.991 | 0.785 / 0.207 / 0.665 / 0.749 / 0.718 |
| B3 c=.075 | 0.903 / 0.736 / 0.854 / 0.960 / 0.991 | 0.783 / 0.151 / 0.665 / 0.658 / 0.673 |
| D1 head on | 0.905 / 0.738 / 0.867 / 0.965 / 0.991 | 0.787 / 0.238 / 0.654 / 0.739 / 0.705 |
| E1 ML last 3 (reference) | 0.908 / 0.745 / 0.870 / 0.963 / 0.991 | 0.788 / 0.222 / 0.652 / 0.735 / 0.710 |
| E2 ML last 6 | 0.907 / 0.734 / 0.865 / 0.964 / 0.991 | 0.787 / 0.183 / 0.652 / 0.711 / 0.707 |
| E3 ML last 9 | 0.910 / 0.749 / 0.868 / 0.964 / 0.991 | 0.787 / 0.282 / 0.650 / 0.737 / 0.718 |
| F1 M3 c=.050 | 0.904 / 0.740 / 0.868 / 0.966 / 0.991 | 0.785 / 0.214 / 0.671 / 0.748 / 0.735 |
| G2 joint c=.050 | 0.906 / 0.741 / 0.868 / 0.966 / 0.992 | 0.785 / 0.246 / 0.651 / 0.751 / 0.688 |
| No-adapter DA-VPT B2 | 0.888 / 0.679 / 0.804 / 0.924 / 0.987 | 0.750 / 0.116 / 0.546 / 0.608 / 0.388 |
| No-adapter ViaPT C3 + ML | 0.854 / 0.645 / 0.760 / 0.878 / 0.975 | 0.721 / 0.088 / 0.499 / 0.461 / 0.381 |

## Artifact và provenance

| Run | Run directory | SHA256 hiện tại của best_acc.pt | Metrics | Artifact/provenance |
|---|---|---|---|---|
| A1 raw M5 | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_a1_raw_m5_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_a1_raw_m5_seed42) | `3ca69184e51fd24bba8d151a2bca7e15338566d4d36041eedfd047a7e170f186` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_a1_raw_m5_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_a1_raw_m5_seed42/run_provenance.json) |
| B1 c=.025 | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_b1_c025_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_b1_c025_seed42) | `5476e36e1f9e3d48ada711a08694e073fe561536f9da82ff8d2c002c6d9ea3d3` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_b1_c025_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_b1_c025_seed42/run_provenance.json) |
| B2 c=.050 (reference) | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_winner_davpt_b2_c050_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_winner_davpt_b2_c050_seed42) | `a969c3751557f9dfb9e730f6ff3815ea9243f31bf161af3ddcf12d959697d216` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_winner_davpt_b2_c050_seed42/test_evaluation/test_metrics.json) | No `run_provenance.json`; historical/legacy outputs |
| B3 c=.075 | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_b3_c075_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_b3_c075_seed42) | `6f100a1b360f924179fc1320785251d78ac4539601e15e9e867b236ceb9ba866` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_b3_c075_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_b3_c075_seed42/run_provenance.json) |
| D1 head on | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_d1_c050_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_d1_c050_seed42) | `ea18ef8c9a1a9111b1130ccbbafca601048544e247e299b2a9eb10b14401ee50` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_d1_c050_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_d1_c050_seed42/run_provenance.json) |
| E1 ML last 3 (reference) | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_e1_ml_last3_c050_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_e1_ml_last3_c050_seed42) | `8029eed81682e8ec8450604836966c4e306f6748dfb85d131df3eaf27d0beb1e` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_e1_ml_last3_c050_seed42/test_evaluation/test_metrics.json) | No `run_provenance.json`; historical/legacy outputs |
| E2 ML last 6 | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_e2_ml_last6_c050_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_e2_ml_last6_c050_seed42) | `c07253ffbb7645a085eb4db23eb6f9747dbe730d04ed10f118783e7da7b89bf0` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_e2_ml_last6_c050_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_e2_ml_last6_c050_seed42/run_provenance.json) |
| E3 ML last 9 | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_e3_ml_last9_c050_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_e3_ml_last9_c050_seed42) | `dd5ef27535e33d16a84506958dbc5f0417022e54090555bea1db629113165d3b` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_e3_ml_last9_c050_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_e3_ml_last9_c050_seed42/run_provenance.json) |
| F1 M3 c=.050 | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed42) | `b4e2c6642aa2a3e2adf04c413a15894f1e4ba91375543d1a9d13503dd7f2e8ea` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_davpt_f1_prompt3_c050_seed42/run_provenance.json) |
| G2 joint c=.050 | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed42) | `a2c38a736997f67305f6e55aa8fb152c791498536ed98e26f99539db67455c9b` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1_seed42/run_provenance.json) |
| No-adapter DA-VPT B2 | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_davpt_b2_c050_r1_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_davpt_b2_c050_r1_seed42) | `a4396eecae14d00baa3a9277170da268c873f6783ee59048856569b2de6ca168` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_davpt_b2_c050_r1_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_davpt_b2_c050_r1_seed42/run_provenance.json) |
| No-adapter ViaPT C3 + ML | [`output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_viapt_c3_ml_b2_c050_r1_seed42`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_viapt_c3_ml_b2_c050_r1_seed42) | `cd9ed2b920f2274ecdc97e055edee2ccc46ce707277c006fd3ea1ae9a4502280` | [`test_metrics.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_viapt_c3_ml_b2_c050_r1_seed42/test_evaluation/test_metrics.json) | [`run_provenance.json`](../../output/migration_20gb_20260917/ijepa_r1/ours/3dino_no_adapter_viapt_c3_ml_b2_c050_r1_seed42/run_provenance.json) |

## Ghi chú

### Hạn chế artifact của run tham chiếu

| Run | Thiếu so với bundle hiện tại |
|---|---|
| B2 c=.050 (reference) | `run_provenance.json`, hash artifact và validation history; reliability files |
| E1 ML last 3 (reference) | `run_provenance.json`, hash artifact và validation history; reliability files |
| G2 joint c=.050 | provenance chỉ có thông tin run cơ bản, không có hash required artifacts; validation history và reliability files |
| Hai ablation no-adapter | provenance không ghi hash required artifacts; validation history và reliability files |


- `A1_raw_m5` là control raw prompt, ML tắt; `F1_prompt3` ở snapshot này là cấu hình được yêu cầu với `c=.050`.
- `B2 c=.050` và `E1 ML last 3` là artifact tham chiếu cũ; metric được đọc từ file nhưng không có provenance chuẩn trong run directory.
- Macro/per-class AUC, macro/per-class F1 và confusion matrix được lưu trong test metrics. Các run queue có provenance đầy đủ cũng ghi predictions/probabilities, reliability, curves, parameter count, peak VRAM và hash artifact. Một số run tham chiếu thiếu reliability bins/diagram hoặc validation history như liệt kê dưới đây.
- File này là snapshot tĩnh tại thời điểm tạo. Bảng live được watcher cập nhật độc lập.

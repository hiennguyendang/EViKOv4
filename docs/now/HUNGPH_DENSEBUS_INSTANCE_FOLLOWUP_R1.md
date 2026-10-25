# 3DINO DenseBus × B/C Follow-up (R1)

> Cập nhật lần cuối: **2026-10-24 11:54:57 ICT** · Trạng thái queue: **COMPLETE**
> Queue này chờ khóa GPU của nghiên cứu seed-42 hiện tại, chạy smoke fusion, rồi thực hiện tuần tự theo yêu cầu.

## Xếp hạng cấu hình B/C theo test accuracy

Chọn theo `test_metrics.json`; nếu accuracy bằng chính xác thì dùng QWK để phá hòa.

| Hạng | Run gốc | B/C mode | Test Accuracy | Test QWK |
|---:|---|---|---:|---:|
| 1 | `3dino_no_adapter_davpt_b2_0inst_nomask_reducedhead_r1_seed42` | `0inst_nomask_reducedhead` | 61.00% | 0.7419 |
| 2 | `3dino_no_adapter_davpt_b2_0inst_masked_nohead_r1_seed42` | `0inst_masked_clshead` | 60.27% | 0.7304 |
| 3 | `3dino_no_adapter_davpt_b2_0inst_masked_reducedhead_r1_seed42` | `0inst_masked_reducedhead` | 60.09% | 0.7305 |
| 4 | `3dino_no_adapter_davpt_b2_45inst_nomask_sharedhead_r1_seed42` | `45inst_nomask_sharedhead` | 59.96% | 0.7273 |
| 5 | `3dino_no_adapter_davpt_b2_45inst_nomask_nohead_r1_seed42` | `45inst_nomask_clshead` | 59.90% | 0.7300 |
| 6 | `3dino_no_adapter_davpt_b2_45inst_masked_sharedhead_r1_seed42` | `45inst_masked_sharedhead` | 59.90% | 0.7224 |
| 7 | `3dino_no_adapter_davpt_b2_45inst_masked_nohead_r1_seed42` | `45inst_masked_clshead` | 59.47% | 0.7305 |

## Queue theo thứ tự

| Bước | Run | Seed | Trạng thái | Test Accuracy |
|---:|---|---:|---|---:|
| 1 | `3dino_densebus_weightedsum_davpt_b2_0inst_nomask_reducedhead_winner_r1_seed42` | 42 | DONE | 62.90% |
| 2 | `3dino_densebus_weightedsum_davpt_b2_0inst_masked_clshead_second_winner_r1_seed42` | 42 | DONE | 66.93% |
| 3 | `3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed43` | 43 | DONE | 67.36% |
| 3 | `3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed44` | 44 | DONE | 66.87% |
| 3 | `3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed45` | 45 | DONE | 66.87% |
| 3 | `3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed46` | 46 | DONE | 66.69% |
| 4 | `3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed43` | 43 | DONE | 67.24% |
| 4 | `3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed44` | 44 | DONE | 66.75% |
| 4 | `3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed45` | 45 | DONE | 67.05% |
| 4 | `3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed46` | 46 | DONE | 67.54% |

### Seed 42–46: trung bình ± SD mẫu

Seed 42 lấy từ queue hiện tại; seed 43–46 lấy từ queue nối tiếp. Các số bên dưới là metric test.

| Cấu hình | Metric | Seed 42 | Mean ± SD (n=5) |
|---|---|---:|---:|
| DenseBus weighted-sum + hybrid vanilla DVPT | Test Accuracy | 68.22% | 67.20% ± 0.62 pp |
| DenseBus weighted-sum + hybrid vanilla DVPT | Test QWK | 0.8293 | 0.8207 ± 0.0057 |
| DenseBus weighted-sum + hybrid vanilla DVPT | Test Macro AUC | 89.82% | 89.61% ± 0.14 pp |
| DenseBus weighted-sum + hybrid vanilla DVPT | Test Macro F1 | 62.72% | 61.16% ± 1.28 pp |
| DenseBus concat + hybrid vanilla DVPT | Test Accuracy | 68.03% | 67.32% ± 0.49 pp |
| DenseBus concat + hybrid vanilla DVPT | Test QWK | 0.8234 | 0.8227 ± 0.0047 |
| DenseBus concat + hybrid vanilla DVPT | Test Macro AUC | 89.87% | 89.58% ± 0.25 pp |
| DenseBus concat + hybrid vanilla DVPT | Test Macro F1 | 62.15% | 61.89% ± 0.47 pp |

## Artifact locations

- Follow-up output root: `/network-volume/EViKO/output/3dino_image_densebus_followup_r1`
- Queue log: `/network-volume/EViKO/output/3dino_image_densebus_followup_r1/queue.log`
- Winner selection: `/network-volume/EViKO/output/3dino_image_densebus_followup_r1/winner_selection.json`
- Fusion smoke log: `/network-volume/EViKO/output/3dino_image_densebus_followup_r1/fusion_smoke.log`

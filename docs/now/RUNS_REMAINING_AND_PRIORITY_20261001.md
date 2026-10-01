# Các run còn cần chạy và thứ tự ưu tiên

Ngày cập nhật: **2026-10-01**

Đây là queue thực thi hiện tại, được đối chiếu với
[`HUNGPH_LIVE_RESULTS_20GB.md`](HUNGPH_LIVE_RESULTS_20GB.md) và
[`DENSENET_MOCO_AND_20GB_RUN_ORDER_20260927.md`](DENSENET_MOCO_AND_20GB_RUN_ORDER_20260927.md).
File này dùng để quyết định run tiếp theo; không tự động mở lại toàn bộ các kế
hoạch exploratory cũ.

## Quy ước trạng thái

- `DONE`: đã có `test_evaluation/test_metrics.json`; run được xem là đã chạy.
- Thiếu `best_acc.pt`, `best_kappa.pt` hoặc `last.pt` ở local chỉ có nghĩa là
  checkpoint chưa được tải về, không phải run chưa chạy.
- `USER STOPPED`: có thể có checkpoint và log, nhưng chưa có test metrics hợp lệ;
  không đưa vào mean nhiều seed.
- Khi chạy lại một run bị dừng, dùng output folder mới và giữ artifact cũ để
  truy nguyên.

## Tóm tắt hiện tại

Đã hoàn tất hoặc đã có test metrics, không cần chạy lại ngay:

- ResNet18 seed42.
- DenseNet121 scratch + R1, seeds42/43/44/45/46.
- DenseNet MoCo linear probe seed42.
- DenseNet MoCo E100 + partial fine-tuning seed42.
- DenseNet MoCo E100 + full fine-tuning seed42.
- I-JEPA linear probe seed42.
- I-JEPA + DenseBus Concat seeds42/43; seed44 còn thiếu.
- I-JEPA + DenseBus Concat + DA-VPT B2 seed42.
- I-JEPA no-adapter + DA-VPT B2 seed42.
- 3DINO linear probe R1 seed42.
- 3DINO DenseBus Concat seed42.
- 3DINO DenseBus Weighted Sum + DA-VPT G2 R1 seeds42/43.
- 3DINO DenseBus Weighted Sum + DA-VPT B2 R1 seeds42/43.
- 3DINO no-adapter + DA-VPT B2 R1 seed42.
- 3DINO no-adapter + ViaPT C3 + B2-style ML R1 seed42.
- Generator/Lite-GRU seed42 đã có test metrics, nhưng train bị user stop sau E29;
  chỉ chạy lại nếu Generator được chọn làm nhánh đóng góp cuối.

## Thứ tự ưu tiên

### P0 - Chạy trước

Đây là các run ảnh hưởng trực tiếp đến kết luận chính hoặc cần nhiều seed để
được dùng làm kết quả chính.

| Thứ tự | Run | Seed còn cần | Mục đích |
|---:|---|---|---|
| 1 | DenseNet MoCo E100 + full fine-tuning R1 | 43, 44 | Hoàn tất đối thủ CNN được SSL khởi tạo; seed42 đã có test. |
| 2 | DenseNet MoCo E100 + partial fine-tuning R1 | 43, 44 | Đối chiếu PEFT/partial với full fine-tuning từ cùng MoCo checkpoint. |
| 3 | New / DenseTransformer | 42, 43, 44 | Baseline Ours chính; hiện chưa có seed hợp lệ nào. |
| 4 | 3DINO DenseBus Weighted Sum + DA-VPT B2 R1 | 44 chạy lại fresh | Hoàn tất bộ 3 seed; seed44 cũ bị dừng ở E14 và không có test metrics. |
| 5 | 3DINO DenseBus Weighted Sum + DA-VPT G2 R1 | 44 | Hoàn tất bộ 3 seed để so sánh cùng nhóm ứng viên. |
| 6 | 3DINO DenseBus Weighted Sum + DA-VPT E1 | 42, 43, 44 chạy clean/verify | Cần đủ ba seed nếu E1 vẫn là ứng viên được đưa vào lựa chọn cấu hình. |
| 7 | Nhánh đóng góp cuối: Generator/Lite-GRU hoặc ViaPT | 42, 43, 44 | Chỉ multi-seed biến thể được chọn làm contribution chính, không chạy cả hai hàng loạt. |

### P1 - Hoàn tất các control quan trọng

| Run | Seed còn cần | Ghi chú |
|---|---|---|
| I-JEPA + DenseBus Concat | 44 | Seeds42/43 đã có test metrics. |
| I-JEPA + DenseBus Weighted Sum | 43, 44 | Cần đủ control concat/weighted trước khi kết luận về cách trộn bus. |
| 3DINO DenseBus Weighted Sum R1 | 43, 44 | Static R1 control cho các nhánh DA-VPT/generator. |
| ConvPass | 42 | Comparator PEFT, chỉ cần một seed trong giai đoạn đầu. |
| ViT-LoRA | 42 | Comparator PEFT, chỉ cần một seed trong giai đoạn đầu. |
| Old / EViKO-v3 | 42 | Historical Ours control, chỉ cần một seed. |

### P2 - Chạy sau khi P0/P1 ổn định

Các run dưới đây có giá trị benchmark hoặc mở rộng, nhưng không nên lấy ngân
sách multi-seed trước các run P0.

- 3DINO DenseBus Weighted Sum legacy pipeline, seeds43/44/45/46.
- 3DINO DenseBus Weighted Sum + DA-VPT B2 legacy pipeline, seeds42/43/44.
- ViT-B ImageNet-21k full fine-tuning, seed42.
- MobileNetV2, seed42.
- EfficientNet-B0, seed42.
- Raw VPT-Deep, seed42.
- AdaptFormer, DVPT, EVP và SSF, mỗi method seed42.
- DenseTransformer + DA-VPT theo winner đã chọn, seeds42/43/44.
- ViT-B no-adapter + DA-VPT theo winner, seed42.
- 3DINO no-adapter + DA-VPT theo winner, seed42.
- I-JEPA + DenseBus Concat + DA-VPT theo winner, seeds42/43/44.
- Các biến thể ViaPT/Generator no-adapter chưa phải final branch.

Các row legacy phải giữ nhãn `legacy_torchio` và không được gộp mean với row
`ijepa_r1`.

## Protocol áp dụng cho mọi run mới

- Chạy solo một GPU process tại một thời điểm.
- Physical train batch `8`, evaluation batch `4`, BF16 AMP.
- Train workers `4`, eval workers `2` theo môi trường 20GB hiện tại.
- 30 epochs, patience `10`, không early-stop trước epoch `25`.
- Adam, `lr=1e-4`, OneCycle max LR `3e-4`, `pct_start=0.2`, weight decay `0`.
- Focal loss, gamma `1.2`, gradient clip `1`.
- Chọn checkpoint theo validation; test chỉ chạy sau khi checkpoint đã được cố định.
- Giữ nguyên các metric: Accuracy, QWK, MAE, RMSE, off-by-one Accuracy, macro và
  per-class AUC, F1, confusion matrix, predictions/probabilities, ECE/reliability,
  training curves, trainable parameters và peak VRAM.
- Trước mỗi run phải kiểm tra CSV, MRI root, pretrained/SSL checkpoint, Python
  environment, source hash, data hash và output path trên server thực tế.
- Nếu đường dẫn hoặc hash khác manifest, dừng và xác nhận trước khi train.

## Quy tắc multi-seed

- DenseNet scratch R1 đã đủ năm seed; không chạy thêm.
- DenseNet MoCo full và partial nên có tối thiểu seeds42/43/44 nếu được dùng làm
  baseline chính.
- B2, G2 và E1 phải dùng cùng protocol và đủ seed trước khi so sánh như các ứng
  viên cùng một quyết định cấu hình.
- Chỉ nhánh Ours cuối cùng mới cần multi-seed; các diagnostic linear probe và
  comparator phụ có thể giữ seed42.
- Không chọn seed, epoch SSL hoặc checkpoint dựa trên test metric.

## Không tự động chạy

Không tự động mở lại các artifact Phase 1/Phase 2 exploratory cũ, G1/G2/G3/G4
không hoàn tất, CORAL/CORN abandoned runs, các run OOM, hoặc run generator bị
dừng trước đây. Chúng chỉ được mở lại khi có quyết định riêng và output folder mới.


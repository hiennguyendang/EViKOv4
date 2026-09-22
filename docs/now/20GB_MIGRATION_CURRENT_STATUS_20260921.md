# Tổng hợp trạng thái migration 20GB — cập nhật 2026-09-22

## Tóm tắt điều hành

Đây là snapshot của toàn bộ migration tại thời điểm **2026-09-22 UTC**.

- Source đang chạy nằm dưới `/network-volume/evk/code`; môi trường dùng Python
  `/network-volume/evk/.venv/bin/python`.
- Server là H100 80GB MIG `2g.20gb`, tiến trình nhìn thấy khoảng **19.625 GiB
  VRAM**, BF16 hoạt động, và cgroup CPU thực tế là **4 CPU** (`cpu.max=
  400000 100000`).
- Queue hiện tại chạy **một process GPU tại một thời điểm**. Run đang chạy là
  `3DINO + DenseBus Weighted Sum R1, seed 42`.
- Kết quả I-JEPA cũ không được dùng làm kết luận vì pipeline input của nó sai
  so với source pretraining R1. I-JEPA đã được chạy lại từ linear probe với
  pipeline đúng.
- Bảng live canonical duy nhất là
  [`HUNGPH_LIVE_RESULTS_20GB.md`](HUNGPH_LIVE_RESULTS_20GB.md). Watcher ghi đè
  snapshot cũ trong file này; checkpoint, log và artifact train không bị ghi
  đè.

## 1. Tình hình source code

### Cấu trúc chính

| Thành phần | Vai trò hiện tại |
|---|---|
| `code/baselines/common/` | Config, DataLoader, runner, checkpoint và evaluator dùng chung cho baseline/I-JEPA/3DINO migration |
| `code/baselines/ijepa/` | ViT-B I-JEPA downstream, DenseBus, DA-VPT và pipeline `ijepa_r1` |
| `code/baselines/densetransformer_3dino/` | Native 3DINO ViT-L/24, SDPA attention, DenseBus và DA-VPT |
| `code/eviko_conv/` | Code EViKO/VPT cũ và các nhánh protocol khác; đã nhận bản sửa tránh copy tensor thừa |
| `code/GAViKO/` | Code pretraining/downstream khác; đã nhận bản sửa tránh copy tensor thừa |
| `docs/3d_mri_pretraining_zoo/` | Source I-JEPA pretraining được dùng làm chuẩn để audit transform, model và split |
| `code/run_migration_seed_grouped.sh` | Queue đang chạy hiện tại |
| `code/update_migration_live_results.py` | Tổng hợp bảng live từ baseline root và re-audit root |
| `code/watch_migration_live_results.sh` | Chạy refresh bảng định kỳ |

`/network-volume/evk` và `/network-volume/evk/code` hiện không có Git repository
riêng để pin một commit source duy nhất. Vì vậy các run phải được xem là
snapshot filesystem; khi chốt paper nên lưu thêm source manifest/hash vào output
root. Source `docs/3d_mri_pretraining_zoo` có Git riêng nhưng working tree hiện
đã có các thay đổi tồn tại từ trước; các phép đối chiếu R1 đã dùng đúng file
source hiện có trong thư mục này.

### Các thay đổi đã thực hiện

1. Thêm [`code/baselines/ijepa/data.py`](../../code/baselines/ijepa/data.py)
   với transform R1: `ForegroundZScore` (foreground trên percentile 20, clip
   `[-5, 5]`), `RandomResizedCrop3D` isotropic scale `0.5..1.0`, rồi
   `RandomFlip3D(axis=-3)`; eval chỉ dùng foreground z-score.
2. Thêm lựa chọn `data_pipeline` trong
   [`code/baselines/common/config.py`](../../code/baselines/common/config.py)
   và [`code/baselines/common/data.py`](../../code/baselines/common/data.py).
   `legacy_torchio` vẫn là mặc định cho các run legacy; I-JEPA queue truyền rõ
   `ijepa_r1`.
3. Bỏ double-wrap `torch.tensor(...)` trên toàn volume khi transform đã trả về
   tensor; dùng `.float()`/`torch.as_tensor(...)`. Bản sửa này có ở common
   loader, `eviko_conv` và `GAViKO`.
4. Giữ model I-JEPA patch-only/no-CLS đúng checkpoint: dùng
   `target_encoder`, 149 keys, 1.000 patch tokens và mean pooling sau LayerNorm;
   không tự thêm CLS token.
5. Thêm queue seed-grouped và watcher scope canonical. Các run mới dùng output
   root riêng để không trộn với artifact I-JEPA cũ.
6. Sửa nhận diện artifact trong watcher để chấp nhận layout thật của runner:
   `test_evaluation/test_metrics.json`, `*_confusion.png`, `*_per_class.csv`
   và `predictions.npz`.

### Sai khác I-JEPA đã được xác định

Queue I-JEPA cũ dùng TorchIO legacy: min-max về `[0,1]` cùng affine/flip và
noise, bias-field, blur, motion hoặc gamma. Source R1 dùng foreground z-score,
crop đa tỉ lệ và flip có kiểm soát. Đây là sai khác lớn về phân phối input của
encoder đã pretrain, nên artifact I-JEPA cũ được giữ để đối chiếu kỹ thuật nhưng
không dùng làm kết luận khoa học.

Audit đã xác nhận các phần còn lại không phải nguyên nhân chính:

- checkpoint `target_encoder` load strict 149 keys;
- kiến trúc ViT hiện tại khớp source, sai số forward chỉ khoảng `1e-5` trên full
  token output và `1e-6` sau pooling;
- CSV/split/nhãn khớp source;
- bản copy transform mới cho kết quả `max_diff=0` trên test đối chiếu.

Chi tiết nằm trong
[`IJEPA_DATA_PIPELINE_AUDIT_20260921.md`](IJEPA_DATA_PIPELINE_AUDIT_20260921.md).

## 2. Tình hình server và môi trường

| Hạng mục | Giá trị đã kiểm tra |
|---|---|
| Root | `/network-volume/evk` |
| Python | `3.10.12`, `/network-volume/evk/.venv/bin/python` |
| PyTorch | `2.3.1+cu121` |
| torchvision | `0.18.1+cu121` |
| CUDA runtime | `12.1` |
| GPU | `NVIDIA H100 80GB HBM3 MIG 2g.20gb` |
| VRAM process thấy | `19.625 GiB` |
| BF16 | Có |
| CPU cgroup quota | `400000 100000` = 4 CPU |
| `os.cpu_count()` | 128 — chỉ là view của host, không phải quota thực tế |
| Dung lượng `/network-volume` | khoảng 127 GB còn trống tại thời điểm kiểm tra |
| Protocol overlay | Không dùng; venv hiện tại tự chứa dependency cần thiết |

`evk_runtime/protocol_site` là overlay import của server lịch sử, không phải
model/data directory. Trên server này overlay để trống có chủ ý; `env_20gb.sh`
chọn chế độ `self_contained_venv` và cho phép không có overlay.

`code/PROTOCOL.md` vẫn ghi cấu hình lịch sử train workers 8/eval workers 4 và
CPU quota 8. Đó là mốc protocol gốc. Do server hiện tại chỉ có quota 4 CPU,
quyết định vận hành đã chốt cho toàn bộ migration hiện tại là **train workers 4,
eval workers 2**. Không dùng hơn 4 worker train: host có thể hiện 128 CPU nhưng
cgroup chỉ cấp 4, nên tăng worker có nguy cơ tranh CPU, context switching và I/O
thrashing.

GPU chỉ chạy một training process. Watcher không dùng GPU; queue master là process
điều phối. Tại snapshot này:

- queue master: `run_migration_seed_grouped.sh --execute`;
- training: `densetransformer_3dino.train`, output tại
  `output/migration_20gb_20260917/ijepa_r1/ours/3dino_densebus_weighted_sum_r1_seed42`;
- watcher duy nhất: `watch_migration_live_results.sh`, scope `canonical`.

## 3. Data và pretrained model

### Dataset

```text
CSV:      /network-volume/data/unified_xray_mri_label.csv
MRI root: /network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy/
```

CSV có 8.149 row:

| Split | Số mẫu |
|---|---:|
| train | 5.698 |
| val | 815 |
| test | 1.636 |

Mỗi file MRI là `.npz`, key `data`, shape `(120, 160, 160)`, dtype gốc
`uint16`. Nhãn chính là 5 lớp KL `0..4` (`--mode ordinal`, tên này chỉ là
cách giữ 5 lớp, không phải ordinal loss).

CSV SHA256 đã kiểm tra:

```text
b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a
```

### Checkpoint

| Model | File dùng | SHA256 / trạng thái |
|---|---|---|
| Native 3DINO | `/network-volume/pretrained/3dino_vit_weights.pth` | `b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c` |
| I-JEPA R1 | `/network-volume/pretrained/mri_vit_base_R1_flip-3_ep300.pth.tar` | `94af6cf8f0cc864620c09912a66ed2cc9582d40a6d5de3edc961386e740a6c80` |
| I-JEPA extracted copy | `/network-volume/pretrained/mri_vit_base_R1_flip-3_ep300.pth` | cùng SHA256 với `.pth.tar`, `cmp` khớp |
| ImageNet ViT-B | `/network-volume/pretrained/vit_base_patch16_224_in21k.pth` | có file; chưa nằm trong queue migration hiện tại |

`.pth.tar` là file gốc được chọn làm đường dẫn canonical cho I-JEPA; `.pth` là
bản giải nén byte-identical nên cả hai đều dùng được.

## 4. Protocol hiện tại

Các run migration hiện tại cố định:

- train batch thật `8`, eval batch `4`, không gradient accumulation;
- BF16 AMP;
- train `num_workers=4`, eval/test `num_workers=2`;
- 30 epoch, patience 10, early stop theo validation Accuracy;
- Adam `lr=1e-4`, OneCycle max LR `3e-4`, `pct_start=0.2`, weight decay `0`;
- gradient clip `1`, focal gamma `1.2`, 5 lớp KL;
- checkpoint được chọn bằng validation, test chỉ chạy sau khi chọn checkpoint;
- native 3DINO dùng SDPA attention, không materialize tensor attention `(B,
  heads, N, N)`.

Riêng nhánh điều kiện seed42 theo yêu cầu vận hành: sau khi từng run hoàn tất,
test Accuracy được dùng như oracle để chọn pipeline R1/legacy cho concat và chọn
`weighted_sum`/`concat` cho DA-VPT. Đây là lựa chọn exploratory có nhìn test, không
được gọi là đánh giá paper unbiased.

Phân biệt pipeline:

- I-JEPA downstream: `ijepa_r1`, đúng source pretraining R1.
- 3DINO weighted sum legacy và DA-VPT legacy: `legacy_torchio`, để giữ đúng
  control đã định nghĩa.
- 3DINO weighted sum R1: `ijepa_r1`, là một control/ablation có tên R1, không
  được đánh đồng với kết quả 3DINO legacy.
- CNN baseline đã hoàn tất dùng pipeline legacy theo run ban đầu.

Quyết định về server cũ: không lấy kết quả cũ làm ground truth và không bắt
buộc reproduce máy cũ; mọi kết luận chính sẽ dựa trên protocol cố định và các
run được thực hiện lại trên server hiện tại. Overlay lịch sử vì vậy là tùy chọn,
không phải điều kiện để chạy.

## 5. Queue 21 run hiện tại

Queue đã đổi sang seed-grouped round-robin: chạy một seed của từng model rồi
mới quay lại seed tiếp theo, thay vì chạy hết một model rồi mới sang model khác.
Thứ tự chính xác:

1. I-JEPA linear probe — seed 42
2. I-JEPA + DenseBus Concat — seed 42
3. I-JEPA + DenseBus Weighted Sum — seed 42
4. I-JEPA + DenseBus Concat + DA-VPT B2_c050 — seed 42
5. I-JEPA no-adapter + DA-VPT B2_c050 — seed 42
6. 3DINO + DenseBus Weighted Sum — seed 42
7. 3DINO + DenseBus Weighted Sum R1 — seed 42 **(đang chạy)**
8. 3DINO + DenseBus Concat — seed 42; chọn `ijepa_r1` nếu weighted-sum R1 có **test Accuracy** cao hơn, ngược lại chọn `legacy_torchio`
9. 3DINO winner + DA-VPT B2_c050 — seed 42; sau concat, so sánh test Accuracy của weighted-sum winner với concat winner rồi chọn `weighted_sum` hoặc `concat`, cùng pipeline R1/legacy của winner
10. I-JEPA + DenseBus Concat — seed 43
11. I-JEPA + DenseBus Weighted Sum — seed 43
12. 3DINO + DenseBus Weighted Sum — seed 43
13. 3DINO + DenseBus Weighted Sum R1 — seed 43
14. 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 — seed 43
15. I-JEPA + DenseBus Concat — seed 44
16. I-JEPA + DenseBus Weighted Sum — seed 44
17. 3DINO + DenseBus Weighted Sum — seed 44
18. 3DINO + DenseBus Weighted Sum R1 — seed 44
19. 3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 — seed 44
20. 3DINO + DenseBus Weighted Sum — seed 45
21. 3DINO + DenseBus Weighted Sum — seed 46

Run concat điều kiện được chèn sau weighted-sum R1 seed42 và trước DA-VPT
seed42. Queue tự skip một run nếu `test_evaluation/test_metrics.json` đã tồn
tại trong đúng output root.

## 6. Kết quả đã có và cách diễn giải

Bảng live hiện tại là nguồn xem tiến độ duy nhất. Snapshot metrics quan trọng:

| Run | Trạng thái / metric test |
|---|---|
| ResNet18 seed 42 | DONE; best validation Accuracy: Accuracy `64.79%`, Kappa `81.07%`, AUC `88.48%` |
| DenseNet121 seeds 42–46 | DONE; best validation Accuracy: `68.02 ± 0.51%`, Kappa `83.32 ± 0.79%`, AUC `89.85 ± 0.17%` |
| I-JEPA linear probe R1 seed 42 | DONE; best-Accuracy checkpoint: Accuracy `55.50%`, Kappa `63.21%`, AUC `82.06%`; best-Kappa checkpoint: Accuracy `56.17%`, Kappa `63.90%`, AUC `81.95%` |
| 3DINO + DenseBus Weighted Sum R1 seed 42 | RUNNING; chưa có metric cuối |
| Các run I-JEPA/3DINO còn lại | PENDING |

Với nhiều seed, bảng ghi **mean ± SD mẫu** chỉ trên các seed đã hoàn tất. Với
một seed, SD để trống vì chưa ước lượng được sai số giữa seed. Test metric không
dùng để chọn checkpoint; ngoại lệ có chủ đích là nhánh chọn architecture/pipeline
seed42 được mô tả ở mục 4.

Artifact I-JEPA linear R1 có `test_metrics.json`, predictions, confusion plot và
per-class CSV. Watcher đã được sửa để nhận đúng tên file có prefix model; vì vậy
cột `FULL` không còn bị báo sai do khác tên file.

Artifact I-JEPA linear cũ ở output root không có `ijepa_r1` cho kết quả:
Accuracy khoảng `42.79%`, Kappa khoảng `18.93%`. Nó được giữ lại để audit sự
khác biệt pipeline, nhưng không nằm trong bảng canonical và không được dùng để
so sánh khoa học với kết quả R1.

## 7. Output và quy tắc bảng kết quả

Hai output root được giữ tách biệt để không ghi đè checkpoint:

```text
Baseline đã hoàn tất:
/network-volume/evk/output/migration_20gb_20260917/baselines/

Queue re-audit hiện tại:
/network-volume/evk/output/migration_20gb_20260917/ijepa_r1/ours/
```

Chỉ có một bảng live được giữ lại:

```text
/network-volume/evk/docs/now/HUNGPH_LIVE_RESULTS_20GB.md
```

Mỗi refresh ghi lại toàn bộ snapshot mới vào file này. Các bảng suffix I-JEPA và
seed-grouped đã được bỏ; bảng lịch sử tên `HUNGPH_LIVE_RESULTS.md` cũng không
còn được dùng làm nguồn kết quả migration hiện tại. Việc dọn bảng không xóa
bất kỳ `output/`, checkpoint, log hay prediction nào.

## 8. Các quyết định đã chốt theo trình tự

1. Chuyển mọi path dữ liệu/pretrained của migration sang `/network-volume/data`
   và `/network-volume/pretrained`, không dựa vào default cũ
   `/network-volume/hieupt-data` hoặc `/network-volume/hungph-data`.
2. Chọn `.pth.tar` I-JEPA làm path canonical; xác nhận `.pth` giải nén byte-identical.
3. Chạy solo trên MIG 20GB; không dựa vào kết quả server cũ vì không reproduce
   được một cách đáng tin cậy ngay trên server cũ.
4. Ghi nhận quota CPU thật là 4; chọn train workers 4 và eval workers 2.
5. Xác nhận bottleneck thời gian chủ yếu nằm ở CPU/I/O/data pipeline, không phải
   chỉ ở VRAM; bỏ double-copy tensor cho các loader liên quan.
6. Audit source I-JEPA và phát hiện mismatch transform nghiêm trọng; sửa pipeline
   R1 và chạy lại từ linear probe.
7. Giữ pipeline legacy cho control CNN/3DINO legacy; chỉ bật R1 khi tên run ghi
   rõ R1 hoặc run thuộc I-JEPA.
8. Sau các bổ sung I-JEPA và 3DINO R1, xếp queue round-robin theo seed như mục 5.
9. Chạy thêm 3DINO DenseBus Concat seed42 sau khi weighted-sum legacy/R1 seed42
   hoàn tất; chọn pipeline bằng **test Accuracy** cao hơn theo yêu cầu mới.
10. Sau concat, chọn biến thể `weighted_sum` hoặc `concat` có test Accuracy cao
   hơn để chạy DA-VPT seed42; pipeline R1/legacy đi theo winner tương ứng.
11. Dùng một watcher canonical và một bảng live duy nhất; refresh mới ghi đè
   snapshot bảng cũ.

## 9. Việc còn lại / rủi ro cần nhớ

- Cần để queue hoàn tất các run còn lại trước khi kết luận model nào thắng; hiện
  mới có CNN baseline và I-JEPA linear R1.
- I-JEPA R1 và 3DINO legacy không phải cùng một input pipeline; các so sánh phải
  ghi rõ đây là protocol/control nào.
- Một số script lịch sử trong `code/` vẫn chứa path server cũ, nhưng launcher
  queue hiện tại truyền path mới qua `env_20gb.sh`/CLI. Không chạy các script lịch
  sử đó nếu chưa audit path.
- Vì `/network-volume/evk/code` không có Git commit pinning, trước khi đóng paper
  nên tạo source manifest/hash bất biến cho đúng snapshot đã chạy.
- Bảng live chỉ phản ánh tiến độ và metric đã sinh; artifact đầy đủ vẫn nằm trong
  output root, không phụ thuộc việc bảng có bị ghi đè hay không.

## Tài liệu tham chiếu

- [`20GB_PROTOCOL_MIGRATION_DECISION_20260917.md`](20GB_PROTOCOL_MIGRATION_DECISION_20260917.md)
- [`IJEPA_DATA_PIPELINE_AUDIT_20260921.md`](IJEPA_DATA_PIPELINE_AUDIT_20260921.md)
- [`../../code/env_20gb.sh`](../../code/env_20gb.sh)
- [`../../code/PROTOCOL.md`](../../code/PROTOCOL.md)
- [`../../code/run_migration_seed_grouped.sh`](../../code/run_migration_seed_grouped.sh)
- [`HUNGPH_LIVE_RESULTS_20GB.md`](HUNGPH_LIVE_RESULTS_20GB.md)

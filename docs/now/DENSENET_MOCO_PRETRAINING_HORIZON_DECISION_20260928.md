# Quyết định về thời lượng pretrain DenseNet MoCo

**Ngày:** 2026-09-28  
**Trạng thái:** DenseNet MoCo seed42 đã resume từ checkpoint hoàn tất E65 và đang chạy detached trên server tới tổng E100; G2 R1 vẫn xếp sau E100.

## Câu hỏi và kết luận ngắn

Anh Hùng khuyên pretrain khoảng 100–300 epoch, lưu checkpoint mỗi 25 hoặc 50 epoch, xem lịch sử loss để tìm đoạn plateau rồi đem checkpoint đi fine-tune. Hướng này hợp lý, nhưng số epoch không nên áp dụng máy móc cho mọi phương pháp.

**Đề xuất cho DenseNet MoCo hiện tại:** xem run E30 là pilot, tiếp tục đến **100 epoch tổng cộng** trước. Đánh giá lại ở E100 bằng xu hướng loss, sức khỏe embedding và một frozen linear probe được chọn theo validation. Chỉ mở rộng lên **150 epoch tổng cộng** nếu các tín hiệu đó vẫn cải thiện. Chưa có cơ sở để quyết định chạy thẳng 300 epoch.

## Bằng chứng từ run MoCo đang có

Run nguồn: [`densenet_moco_r1_ssl_seed42`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42/)

| Thiết lập | Giá trị thực tế |
|---|---|
| Dữ liệu | Chỉ train split, 5.698 MRI; `ijepa_r1` |
| Batch | B10 vật lý, hai view từ mỗi MRI |
| MoCo | queue 4.096, temperature 0,2, momentum 0,999 |
| Tối ưu | AdamW, LR 1e-4, weight decay 1e-4, BF16 |
| Lịch LR | Không có scheduler; LR giữ cố định |
| Đã chạy | 30 epoch, 569 bước/epoch, 17.070 bước tổng |
| Thời gian | 15.948,6 giây, khoảng 4,43 giờ |

Loss trung bình theo epoch được tính lại từ 569 dòng step log mỗi epoch:

| Epoch | Loss trung bình |
|---:|---:|
| 1 | 6,5067 |
| 10 | 4,8941 |
| 20 | 4,4007 |
| 21 | 4,3640 |
| 25 | 4,2559 |
| 26 | 4,2302 |
| 27 | 4,2122 |
| 28 | 4,1918 |
| 29 | 4,1688 |
| 30 | 4,1556 |

Loss E21→E30 giảm **4,78%**. Trung bình 5 epoch E26–30 thấp hơn trung bình E21–25 **2,62%**. Vì vậy loss vẫn đang giảm ở cuối run; E30 chưa thể được xem là plateau theo tiêu chí thực dụng đề xuất bên dưới.

`last.pt` ở E30 là checkpoint để resume; `final.pt` và `encoder_q_only.pt` là artifacts của E30. Các snapshot đầy đủ hiện có ở E10 và E20; E30 được giữ qua `final.pt`. `last.pt`/`final.pt` khoảng 193 MiB, `encoder_q_only.pt` khoảng 44 MiB. Phân vùng còn khoảng 148 GB, nên giữ thêm snapshot không tạo áp lực lưu trữ đáng kể.

## Vì sao không lấy thẳng con số 100–300

Trong repo I-JEPA cho bài toán MRI này, config R1 đặt 300 epoch và trainer giữ `latest` mỗi epoch, snapshot định kỳ mỗi 50 epoch ([README](../3d_mri_pretraining_zoo/README.md), [config R1](../3d_mri_pretraining_zoo/configs/mri_vit_base_R1.yaml), [trainer](../3d_mri_pretraining_zoo/src/train.py)). Đây là tiền lệ hữu ích cho cách lưu checkpoint. Tuy nhiên, đó là I-JEPA với ViT và objective khác; nó không chứng minh DenseNet MoCo cũng cần 300 epoch.

MoCo v2 paper dùng 200 epoch trong thiết lập ImageNet của họ ([paper](https://arxiv.org/abs/2003.04297)). Đây cũng không phải mốc bắt buộc cho dataset MRI 5.698 ca và implementation MoCo v2-style riêng của project. Tên phương pháp, số epoch và loss scale không đủ để khẳng định hai recipe tương đương.

Pretraining loss plateau là một tín hiệu, không phải tiêu chí duy nhất để chọn checkpoint. Loss có thể tiếp tục giảm chậm trong khi chất lượng downstream đã đứng yên; ngược lại, plateau của loss không tự chứng minh embedding tốt. Cần xem thêm embedding có suy biến/collapse không và frozen probe có chuyển giao tốt hơn không.

## Kế hoạch được đề xuất

### 1. Giữ nguyên mốc E30

Giữ nguyên frozen linear probe E30 đến khi controller hoàn tất xác nhận artifacts. Trainer đã ghi `DONE` ở epoch 30; không thay checkpoint đầu vào hoặc restart probe. Dùng kết quả validation của nó làm mốc pilot; test E30 chỉ ghi nhận thăm dò, không dùng để chọn epoch pretrain tiếp theo.

### 2. Mở rộng cùng pilot đến E100

Sau khi probe E30 hoàn tất, người dùng đã duyệt khởi chạy tiếp từ `last.pt` E30 với **tổng horizon 100 epoch** — tức thêm 70 epoch, không phải thêm 100. Run được lưu vào thư mục mới để giữ nguyên E30 artifacts mà probe tham chiếu. Giữ cùng seed, B10, dữ liệu, augmentation, queue, optimizer và LR để đây là phép thử tác động của thời lượng trong cùng recipe.

Giữ `last.pt` theo từng epoch để phục hồi run và tạo snapshot đầy đủ bất biến ở tổng epoch **50, 75, 100**. Snapshot E10/E20/E30 cũ vẫn được giữ riêng. Controller continuation mới theo dõi và ghi snapshot E50/E75/E100; watcher E30 cũ không bị sửa.

### 3. Kiểm tra ở E50, E75 và E100

Ở mỗi mốc, tổng hợp rolling mean loss theo các cửa sổ 10 epoch. Một tiêu chí vận hành ban đầu cho plateau là loss trung bình giảm **dưới 1% trong hai so sánh 10-epoch liên tiếp**, đồng thời các chỉ số embedding không xấu đi. Đây là ngưỡng thực dụng để review, không phải định luật hay ngưỡng phổ quát.

Theo dõi thêm effective rank và độ phân tán của embedding trên cùng một tập con cố định, không dùng nhãn và chỉ lấy MRI từ train split. Dùng cùng preprocessing và chế độ eval ở mọi checkpoint. Nếu loss giảm nhưng effective rank/variance sụt mạnh, không xem đó là tiến bộ đủ để tiếp tục.

Ở E100, chạy frozen linear probe theo protocol giữ nguyên cho checkpoint E100 và so sánh **validation** với probe E30. Nếu cần chọn checkpoint trong E50/E75/E100, áp dụng trước một quy tắc validation thống nhất; chỉ chạy test một lần sau khi đã chốt checkpoint. Fine-tune toàn phần chỉ nên là bước sau khi frozen probe cho thấy representation có ích.

### 4. Quyết định sau E100

- **Dừng ở E100** nếu loss đã plateau và embedding ổn định, hoặc nếu frozen probe không cải thiện theo validation.
- **Mở rộng đến E150 tổng cộng** nếu loss vẫn cải thiện rõ, embedding khỏe, và validation probe cũng có tín hiệu tốt.
- Chỉ cân nhắc **E300** nếu E100→E150 tiếp tục cho lợi ích downstream rõ ràng hoặc nếu muốn thực hiện một thí nghiệm dài đã khai báo trước. Không dùng 300 chỉ vì config I-JEPA có 300.

## Chi phí dự kiến

Ước lượng tuyến tính theo 30 epoch đã đo, khoảng 8 phút 52 giây/epoch. Throughput thực có thể đổi theo tải máy và đọc dữ liệu.

| Tổng epoch | Bước xấp xỉ | Thời gian tổng xấp xỉ | Thời gian thêm từ E30 |
|---:|---:|---:|---:|
| 100 | 56.900 | 14,8 giờ | 10,3 giờ |
| 150 | 85.350 | 22,1 giờ | 17,7 giờ |
| 300 | 170.700 | 44,3 giờ | 39,9 giờ |

## Điều kiện provenance khi resume

1. Resume từ [`last.pt` E30](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42/last.pt), SHA256 `42c06ff0c8f2d6333a20d3e49987d95d627169b37aa66267cb2e683d7a8fc276`.
2. Ghi output mới, ví dụ `baselines/densenet_moco_r1_ssl_seed42_continue_to100/`; không ghi đè run E30.
3. Trainer khôi phục query/key encoder, projector, queue, optimizer, global step và RNG state. Augmentation RNG bên trong worker không được đảm bảo khôi phục bit-exact sau restart.
4. Giữ nguyên LR 1e-4 trong continuation để không đổi recipe giữa chừng. Nếu muốn dùng cosine scheduler như recipe MoCo v2 khác, cần thiết kế và chạy recipe đó từ đầu; không đổi LR giữa chừng rồi gộp kết quả như cùng một run.
5. Khi resume vào thư mục mới, `meta.runtime.mean_loss` và log mới có thể chỉ phản ánh đoạn tiếp nối. Tính loss tổng hợp từ JSONL step log E1–E100 của cả hai thư mục; không báo `mean_loss` của đoạn resume như trung bình toàn run.

Lệnh nguồn và cấu hình chính xác được lưu trong [`command.txt`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42/command.txt) và [`meta.json`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42/meta.json). Source resume nằm trong [`densenet_MoCo/train.py`](../../code/baselines/densenet_MoCo/train.py) và checkpoint loader trong [`src/checkpoint.py`](../../code/baselines/densenet_MoCo/src/checkpoint.py).

## Trạng thái các run hiện tại

- MoCo SSL E30 seed42 đã hoàn tất; artifacts gốc được giữ nguyên.
- Frozen linear probe seed42 dùng `encoder_q_only.pt` E30 đã được controller xác nhận `COMPLETE` lúc **09:41:17 UTC**; validation best E24 là Accuracy `49,57%`, QWK `0,5240`.
- Continuation tới E100 bị mất process sau khi phiên tool/terminal kết thúc. Log dừng **2026-09-28 15:45 UTC**, khi total E66 còn dang dở ở step `37,528`; `last.pt` hợp lệ tại E65, step `36,985`. Log cgroup ghi `oom=0`, `oom_kill=0`, và không có completion marker.
- Lần chạy ban đầu không được detach khỏi phiên tool. Không thể chứng minh máy local là nguyên nhân duy nhất, nhưng process đã gắn với phiên đó thay vì một supervisor server bền vững. Quy tắc khắc phục đã được thêm vào protocol 20GB.

## Quyết định đề xuất

**Horizon đã khởi chạy: E100 tổng cộng, với checkpoint E50/E75/E100.** E100 là điểm review, không phải cam kết chạy thẳng đến E300. Chỉ mở rộng lên E150 nếu loss, embedding diagnostics và frozen validation probe cùng ủng hộ.

## Cập nhật thực thi — 2026-09-28

Người dùng đã duyệt thực hiện đề xuất sau khi linear probe E30 được xác nhận `COMPLETE` lúc 09:41:17 UTC. Continuation bắt đầu lúc **10:30:12 UTC**:

- Output: [`densenet_moco_r1_ssl_seed42_continue_to100`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/).
- Controller/log: [`run_densenet_moco_continue_to100.py`](../../output/migration_20gb_20260917/controllers/run_densenet_moco_continue_to100.py), [`controller.log`](../../output/migration_20gb_20260917/controllers/densenet_moco_continue_to100/controller.log).
- Resume source: E30 `last.pt`, SHA256 `42c06ff0c8f2d6333a20d3e49987d95d627169b37aa66267cb2e683d7a8fc276`. Original E30 directory and E30 linear probe remain untouched.
- Protocol: seed42, total target E100, B10, 4 workers/4 CPU threads, BF16, K4096, LR 1e-4. At 10:30:32 UTC log reached global step 17.083 at zero-based epoch 30 (the first continuation epoch, total E31); MIG usage was about 18.0 GiB of 19.6 GiB.
- Admission passed: CSV/source/checkpoint hashes matched expected lineage, cgroup quota was four CPUs, CUDA/BF16 worked, 19.45 GiB was free before launch, and the resume RNG-state compatibility check passed.
- Checkpoint archive in the continuation folder already contains copied E10/E20/E30. The active controller will save E50 and E75 from `last.pt`, then E100 from `final.pt`. Training log includes E1–E30 and appends continuation steps.
- At the measured E30 speed, another 70 epochs were initially estimated at about 10.3 hours. By 11:57 UTC the continuation had reached total E41 (zero-based epoch 40), global step 22,835. The observed pace implies roughly 8.5–9 hours remain, with a provisional finish around **20:30–21:00 UTC**, if throughput stays similar. The controller and trainer processes were alive and holding the training GPU lock.

Two launches stopped before the first optimizer step. Attempt 1 had an incomplete `PYTHONPATH`; attempt 2 exposed a resume bug where `torch.load(map_location='cuda')` also mapped saved CPU RNG byte tensors to CUDA. Both startup logs are preserved in `attempts/launch_01/` and `attempts/launch_02/`. `restore_rng_state` now explicitly moves Torch, CUDA and DataLoader RNG tensors to CPU before restoring them. An admission smoke using the actual E30 checkpoint passed before the successful launch.

The continuation records its source hash separately from the parent E30 hash. The MoCo package change is limited to RNG restoration; other changed project files are listed in `lineage.json` and are outside the `densenet_MoCo.train --stage ssl` import path. The exact new package and whole-project hashes are in `run_provenance.json` and `source.sha256`.

## Recovery — 2026-09-29

At **00:49 UTC**, the continuation was relaunched through a detached server-side
recovery controller. Before resuming, it verified the four-CPU quota
(`400000 100000`), PyTorch `2.3.1+cu121`, CUDA 12.1, H100 MIG `2g.20gb`, BF16,
and `19.45 GiB` free VRAM. Loading the E65 checkpoint and restoring its RNG
state passed with `19.24 GiB` free. The original partial stdout and full
JSONL log are preserved in
[`attempts/interrupted_20260928_1545Z/`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/attempts/interrupted_20260928_1545Z/).

The immutable recovery checkpoint is
[`epoch_065.pt`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/checkpoint_snapshots/epoch_065.pt): payload epoch index 64, global step `36,985`, SHA256
`b28fbd555100fea1e8c29827979effd5c6145f337dc00a3f218f89b6a0d52e63`. The
partial total E66 rows were removed from the canonical JSONL and E66 is being
replayed from this checkpoint. The run still targets total E100, B10, 4 workers
and 4 CPU threads, BF16, K4096, seed42, unchanged LR and data pipeline.

The recovery controller is PID `89021` and trainer PID `89238`; both were
verified in detached server sessions (`PPID=1` for the controller), and the
shared GPU lock is held. The canonical live-results watcher PID `46654` remains
alive independently.

From the measured E50→E65 interval (`~8m50s/epoch`), the remaining 35 epochs
are estimated at about **5h09m**. With recovery beginning at 00:49 UTC, the
provisional E100 finish is **around 06:00 UTC on 2026-09-29** (roughly 05:45–
06:30 if throughput varies). This is an estimate; checkpoint saving and any
resource fluctuation can move it.

## Loss trend review — 2026-09-29 02:24 UTC

The canonical JSONL contains 76 complete epochs through E76; E77 is in progress
at 82/569 steps. Epoch loss below is the mean of the 569 per-step MoCo losses.
The fixed-horizon plateau check uses consecutive, non-overlapping 10-epoch
windows and requires **two successive drops below 1%**.

| Completed window | Mean loss | Change from preceding 10-epoch window |
|---|---:|---:|
| E46–E55 | 3.927763 | — |
| E56–E65 | 3.875699 | −1.326% |
| E66–E75 | 3.833845 | −1.080% |

Loss is still trending down, while the rate of improvement is shrinking. The
latest 10-epoch decrease is only 0.08 percentage points above the 1% cutoff,
so the curve looks close to flattening, but the declared plateau rule is **not
met yet**: neither of the last two comparisons is below 1%. The latest complete
epoch, E76, has mean loss `3.810902`; E77 is not included because it is partial.
The immutable E75 snapshot was saved at 02:15 UTC.

Under this rule, the next comparison becomes available after E85 and a second
consecutive comparison after E95. Loss alone will not decide whether to extend
past E100: at E100, also inspect train-only embedding variance/effective rank
and compare a frozen linear probe using validation metrics. Do not use test
metrics to choose the pretraining epoch.

## Plateau check update — 2026-09-29 05:30 UTC

The JSONL now has 97 complete epochs; E98 is in progress at 508/569 steps. The
next two complete window comparisons are both below the predeclared 1% cutoff:

| Completed window | Mean loss | Decrease from preceding window |
|---|---:|---:|
| E66–E75 | 3.833845 | −1.080% |
| E76–E85 | 3.798500 | −0.922% |
| E86–E95 | 3.772830 | −0.676% |

Therefore the **loss-based plateau criterion is met at E95**: the last two
successive 10-epoch comparisons each decreased by less than 1%. The curve still
drifts downward, but only gradually; recent complete epoch means are about
`3.76`. This confirms a plateau in the loss trend under our operational rule,
not that the representation itself has stopped improving. Keep the planned
horizon at E100, then check embedding health and validation-selected frozen
linear-probe performance before deciding whether any longer pretraining is
worthwhile.

## User hold on downstream runs — 2026-09-29 05:42 UTC

The user requested no G2 or other follow-on run until they review the
pretraining. The detached G2 waiter (PID `89599`) was stopped before MoCo E100
completed. Its state is `USER_HOLD`, recorded in
`controllers/3dino_densebus_davpt_g2_after_moco100/user_hold.json`; the G2 run
directory does not exist. Do not restart the waiter or launch another
downstream run after E100 until the user gives a new instruction. At hold time,
MoCo remained active in its final epoch at global step `56,502/56,900`.

## Final E100 loss analysis and recommendation — 2026-09-29 05:51 UTC

The MoCo continuation completed total E100 at **05:49:13 UTC**, with all
56,900 steps present (569 in every epoch). The total step-weighted mean loss is
`4.148944`; the continuation segment E31–E100 averages `3.878464`; E100 itself
averages `3.750265`. The epoch mean declined from `6.506712` at E1 to
`3.750265` at E100, a 42.36% reduction. The full training curve and the
machine-readable summaries are saved under the run's `analysis/` folder:

- [`loss_curve_total_e100.png`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/analysis/loss_curve_total_e100.png)
- [`loss_by_epoch_e100.csv`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/analysis/loss_by_epoch_e100.csv)
- [`loss_windows_e100.csv`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/analysis/loss_windows_e100.csv)

The final fixed E1-anchored 10-epoch windows are:

| Window | Mean loss | Decrease from previous window |
|---|---:|---:|
| E61–E70 | 3.852434 | 1.249% |
| E71–E80 | 3.815616 | 0.956% |
| E81–E90 | 3.785113 | 0.799% |
| E91–E100 | 3.762180 | 0.606% |

The planned plateau rule (two successive 10-epoch decreases below 1%) is met;
the last three decreases are all below 1%. The last five-epoch means also
continue to drift down only slightly: E86–E90 `3.779008`, E91–E95 `3.766652`,
and E96–E100 `3.757708`. This is a clear loss plateau under the operational
criterion, though not a perfectly flat loss and not proof that the embedding
has stopped improving.

**Recommendation:** do not extend MoCo to E150 based on this loss curve alone.
The planned E100 horizon is complete and the loss criterion is already met.
The useful next evidence is a train-only embedding-health check (variance and
effective rank) plus a frozen linear probe from the E100 query encoder, compared
against the existing E30 probe using validation Accuracy/QWK. Use validation to
decide whether extra pretraining has downstream value; inspect test only after
the comparison rule is fixed. No such probe or G2 run was launched here. The
G2 queue remains `USER_HOLD` pending the user's decision.

## E30/E100 representation check and E100 frozen probe — 2026-09-29

The user authorized the diagnostic experiment and the E100 probe. The G2
DA-VPT run remains **`USER_HOLD`**; this work does not resume that queue.

### Protocol

1. Extract frozen query-encoder embeddings from the fixed E30 and E100
   checkpoints for the same deterministic cohort of 1,024 unique MRI paths
   selected only from the `train` split. Select by ascending SHA256 of
   `densenet-moco-embedding-v1|<mri_path>` (path breaks hash ties). The
   selection reads only `subset` and `mri_path`; labels are not loaded.
2. Use the exact deterministic R1 evaluation transform
   (`ForegroundZScore` + `ToTensor3D`) and evaluation mode for both encoders.
   Do not fit or update any model weights. Report feature variance, near-zero
   feature dimensions, covariance effective rank / participation ratio, and
   mean off-diagonal cosine similarity. These are train-only representation
   diagnostics, not model-selection metrics.
3. Train one E100 frozen linear probe with the same seed, architecture,
   optimizer, schedule, early-stop rule, batch sizes, loss and R1 pipeline as
   the completed E30 probe. The E30 probe's recorded source hashes for the
   transfer/model/data/runner files match the current files. Compare the
   validation Accuracy and QWK against E30; keep each metric's validation
   maximum as reported by the trainer. Do not use test results to choose a
   pretraining horizon. The E100 probe's standard post-selection test report
   is retained for reporting only.
4. Run sequentially under `GPU_TRAIN.lock`, with four CPU workers/threads,
   BF16 and a detached server-side controller. Preserve logs, commands,
   checkpoint/data/code hashes, cohort manifest, metrics and plot. No extra
   MoCo epochs or other downstream runs are scheduled by this experiment.

### Outputs

- Embedding script and outputs:
  [`analysis/embedding_health_e30_e100/`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/analysis/embedding_health_e30_e100/).
- E100 frozen probe:
  [`densenet_moco_r1_linear_probe_e100_seed42/`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_linear_probe_e100_seed42/).
- Detached controller and durable state:
  [`moco_e100_validation_and_embedding/`](../../output/migration_20gb_20260917/controllers/moco_e100_validation_and_embedding/).

Execution status and findings will be appended here after the controller
finishes.

**Process correction — 2026-09-29 06:10 UTC:** the initial detached controller
initialized CUDA during its admission check and then launched the GPU child.
Although it scheduled only one experiment stage at a time, both controller and
child appeared as CUDA processes, which violates the one-GPU-process protocol.
The run was stopped immediately. The embedding extraction had completed; the
E100 probe stopped in the first batch of E1, before any epoch checkpoint or
validation. Its command and partial training log are preserved in
[`densenet_moco_r1_linear_probe_e100_seed42_attempt_01_two_cuda_contexts_20260929_0610`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_linear_probe_e100_seed42_attempt_01_two_cuda_contexts_20260929_0610/).
The controller has been changed to remain CPU-only, run GPU admission as a
short-lived process that exits before a GPU experiment starts, and reuse the
already-verified complete embedding outputs. The E100 probe will then run as
the only CUDA process while holding the shared lock.

## Execution update — 2026-09-29 06:16 UTC

The corrected controller passed admission at **06:15:43 UTC** and restarted
the E100 frozen probe. Controller PID `98012` is detached (`PPID=1`) and holds
`GPU_TRAIN.lock`; at the post-launch process-table check, `nvidia-smi` listed
only trainer PID `98023` as a CUDA process. The controller itself is CPU-only.
The short-lived CUDA/BF16 preflight exited before the trainer started. The
probe is using the original E30 settings: R1, seed42, frozen encoder, train/eval
B8/B4, 4 workers, BF16, 30 epochs with patience 10 and minimum epoch 25.

Admission confirmed Python 3.10.12, PyTorch 2.3.1+cu121, CUDA 12.1, H100 MIG
2g.20gb, BF16 support, 19.45 GiB free at admission, four CPUs
(`cpu.max=400000 100000`), the pinned CSV SHA256, and all 5,698 unique train
paths. The seven transfer/model/data/runner source files match the source
manifest of the E30 linear probe. The G2 queue remains `USER_HOLD`.

The deterministic, label-free embedding diagnostic completed on 1,024 train
volumes. It found no dead dimensions under the declared `std < 1e-6` check.
The covariance is concentrated in a small number of directions at both
horizons: 9 components explain 90% of variance and 13 explain 95%. E100's
effective rank decreased slightly (9.20 to 8.91) and participation ratio
decreased (5.40 to 4.87); meanwhile, mean feature variance rose from 0.0938 to
0.1146 and mean pairwise cosine fell from 0.5970 to 0.5306. This is mixed
evidence: no obvious collapse, but these diagnostics alone do not show that
E100 transferred better. The frozen validation probe remains the deciding
downstream evidence.

| Diagnostic | E30 | E100 |
|---|---:|---:|
| Effective rank | 9.20 | 8.91 |
| Participation ratio | 5.40 | 4.87 |
| Components for 90% / 95% variance | 9 / 13 | 9 / 13 |
| Mean feature variance | 0.09378 | 0.11461 |
| Mean off-diagonal cosine | 0.59703 | 0.53059 |
| Dead dimensions (`std < 1e-6`) | 0 / 1,024 | 0 / 1,024 |

The figure and raw artifacts are in
[`embedding_health_e30_e100/`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_ssl_seed42_continue_to100/analysis/embedding_health_e30_e100/).
The E100 probe started at **06:15:43 UTC**. The previous E30 probe took about
2h21m including final evaluation, so a provisional finish is **around
08:35–08:45 UTC**, assuming similar throughput. Its validation/test metrics
will be recorded here when it finishes; test metrics will not drive the
pretraining-horizon recommendation.

## E100 frozen probe result — 2026-09-29 08:35 UTC

The corrected controller completed successfully at **08:35:30 UTC**. The E100
frozen probe ran all 30 epochs; best validation Accuracy occurred at E22. The
validation score maxima below are tracked independently: the maximum-QWK
checkpoint can be from a different epoch than the maximum-Accuracy checkpoint.

| Validation metric | E30 encoder | E100 encoder | Change |
|---|---:|---:|---:|
| Best Accuracy | 49.57% (E24) | 49.69% (E22) | +0.12 pp |
| Best QWK, independent maximum | 52.40% (E9) | 53.96% (E16) | +1.55 pp |
| QWK at best-Accuracy checkpoint | 49.76% (E24) | 53.17% (E22) | +3.41 pp |

The trainer tested both validation-selected checkpoints after training. The
test numbers below are for reporting; do not use them to decide the horizon.

| Test metric/checkpoint | E30 encoder | E100 encoder | Change |
|---|---:|---:|---:|
| Accuracy, best-Accuracy checkpoint | 50.92% | 51.47% | +0.55 pp |
| QWK, best-Accuracy checkpoint | 0.5477 | 0.5584 | +0.0107 |
| Macro AUC, best-Accuracy checkpoint | 0.7638 | 0.7742 | +0.0104 |
| Accuracy, best-QWK checkpoint | 49.88% | 51.22% | +1.34 pp |
| QWK, best-QWK checkpoint | 0.5533 | 0.5665 | +0.0132 |

The validation evidence favors E100 modestly on Accuracy and more clearly on
QWK, including QWK at the Accuracy-selected checkpoint. The test metrics move
in the same direction, but remain descriptive only. This is still one probe
seed and a single frozen-transfer comparison; it does not establish that a
longer pretraining horizon will help. Test performance also remains weak on
the underrepresented KL grades: the E100 best-Accuracy checkpoint has zero
recall on KL1 and 2% recall on KL4.

**Recommendation:** retain E100 as the stronger current MoCo checkpoint, but
do not automatically extend to E150. If further evidence is needed before
choosing a downstream run, repeat the frozen E30/E100 probe comparison with
another head/data-order seed. No run was queued by this recommendation; G2
remains `USER_HOLD`.

Artifacts: [E100 probe directory](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_linear_probe_e100_seed42/), [E100/E30 comparison JSON](../../output/migration_20gb_20260917/controllers/moco_e100_validation_and_embedding/comparison.json), and [controller state](../../output/migration_20gb_20260917/controllers/moco_e100_validation_and_embedding/state.json).

## E100 partial and full fine-tuning — queued by user 2026-09-29

The user requested two supervised transfer runs initialized from the E100
MoCo `encoder_q_only.pt`, seed `42`, R1: partial fine-tuning first, then full
fine-tuning. They are separate runs and will execute serially under one
detached CPU-only controller and the shared `GPU_TRAIN.lock`. No G2 or other
job will be started by this queue.

Both runs keep the completed probe's downstream settings: ordinal 5-class
focal loss (`gamma=1.2`), B8/B4, 4 workers, BF16, 30-epoch horizon,
Accuracy-based early stopping (`patience=10`, minimum epoch 25), Adam
`lr=1e-4`, OneCycle max LR `3e-4`, `pct_start=.2`, gradient clip 1, and no
weight decay. Partial unfreezes the final DenseNet block plus `norm5`
(`unfreeze_last_n=1`) and the classifier: **3,344,901** trainable parameters.
Full fine-tuning trains all **11,247,749** parameters. Both initialize from
the same pinned E100 encoder SHA256
`57fe3764453650e4efa3120841e50ead8965fa8e0c687d699db64b42688a8c7d`.

Capacity is supported by the completed DenseNet121 R1 full-fine-tuning seed42
run at the same B8/BF16/four-worker settings: it measured **10.94 GiB
allocated / 14.80 GiB reserved** on the current 19.625-GiB MIG slice. The
partial run trains fewer parameters and should use less activation memory.
Before launch, verify the idle GPU, four-CPU quota, free VRAM, pinned CSV and
checkpoint hashes, and ensure both target output directories are unused.

Outputs:

- [`densenet_moco_r1_partial_finetune_e100_seed42/`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_partial_finetune_e100_seed42/)
- [`densenet_moco_r1_full_finetune_e100_seed42/`](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed42/)
- Controller and state: [`densenet_moco_e100_partial_full_seed42/`](../../output/migration_20gb_20260917/controllers/densenet_moco_e100_partial_full_seed42/)

The queue started at **2026-09-29 08:47:37 UTC**. The partial run entered
training at **08:47:42 UTC** (trainer PID `100856`); the only CUDA process is
this trainer. Startup logged **3,344,901** trainable parameters and entered
epoch 1. The controller will launch full fine-tuning only after partial exits
successfully and the GPU process table is empty. Current state and logs are in
the controller directory linked above. Validation/test metrics will be added
after both runs finish.

## Comparison with the I-JEPA zoo partial fine-tuning recipe — 2026-09-29

The active MoCo partial run is **similar in broad strategy and uses the R1
input pipeline, but it is not the same downstream recipe** as the I-JEPA zoo's
canonical R1 ViT run.

| Setting | Active MoCo partial run | I-JEPA zoo R1 partial default |
|---|---|---|
| Initialization/model | MoCo E100 DenseNet121 query encoder | I-JEPA E300 ViT-B/12-block encoder |
| Trainable backbone | Final DenseNet dense block + `norm5` + 5-class head (3,344,901 / 11,247,749 = **29.74%**) | Last 4 of 12 ViT blocks + final LayerNorm + head (28,356,869 / 88,187,909 = **32.16%**) |
| Input transforms | `ijepa_r1`: foreground z-score, random resized 3D crop (0.5–1.0), depth flip; eval z-score | Same R1 transform contract by default |
| Loss | Focal, gamma 1.2 | Focal, gamma 1.2 |
| Batch / workers / precision | B8, 4 workers, BF16 | B16, 8 workers by defaults; no AMP flag in the downstream CLI |
| Optimizer/schedule | Adam, LR 1e-4, OneCycle max LR 3e-4, no weight decay | AdamW, peak LR 5e-4, layer decay 0.75, 5-epoch warmup then cosine to 1e-6, weight decay 0.05 |
| Epoch stopping | 30-epoch cap, patience 10, early stopping allowed from epoch 25 | 30-epoch loop; source counter is 100, so the default run effectively uses the full horizon |

The `R1` label on the active run refers to the shared MRI preprocessing/data
contract. It does not mean the run uses I-JEPA weights or reproduces the zoo's
optimizer, layer-unfreezing depth, or ViT architecture. This comparison does
not change the already-running MoCo queue; interpret its result as MoCo
DenseNet partial transfer under the logged settings.


## E100 partial/full fine-tuning results — 2026-09-29

The detached sequential queue completed at **2026-09-29T14:04:37Z**. Both runs were initialized from the same E100 encoder and tested after validation-based selection. Test results are retained for reporting only; the runs were not selected using test metrics.

| Transfer mode | Trainable params | Best val Accuracy | Best val QWK* | Test Accuracy (best Acc) | Test QWK (best Acc) | Peak reserved VRAM |
|---|---:|---:|---:|---:|---:|---:|
| partial | 3,344,901 | 58.4049% | 0.7000 | 58.9853% | 0.7093 | 2.45 GiB |
| full | 11,247,749 | 68.5890% | 0.8205 | 66.3203% | 0.8228 | 14.80 GiB |

*Validation Accuracy and QWK maxima are tracked independently and may belong to different epochs. The controller, per-run commands, logs, manifests and full test outputs are linked below. No additional queue was started; G2 remains `USER_HOLD`.

- [densenet_moco_r1_partial_finetune_e100_seed42](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_partial_finetune_e100_seed42/)
- [densenet_moco_r1_full_finetune_e100_seed42](../../output/migration_20gb_20260917/baselines/densenet_moco_r1_full_finetune_e100_seed42/)
- [Controller state](../../output/migration_20gb_20260917/controllers/densenet_moco_e100_partial_full_seed42/state.json)

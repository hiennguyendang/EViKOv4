# Handoff: quét ảnh hưởng DA-VPT trên 3DINO W24 và backfill artifact hai checkpoint

> Snapshot thiết kế gốc: **2026-08-02**; cập nhật thực thi: **2026-08-05 UTC**. Phần thiết kế ban đầu được
> giữ để giải thích các factor, nhưng danh sách run thực tế đã thay đổi. Trạng thái và provenance quyết định
> hiện hành nằm duy nhất tại `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`.
> Trước khi sửa code hoặc launch, phải đọc thêm `PROJECT_STATE.md`, `code/PROTOCOL.md`,
> `3DINO_DECISION4_ANALYSIS.md`, `DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md` và
> `REPRODUCIBILITY_AND_DAVPT_BATCH.md`.

## 0. Mục tiêu và câu trả lời ngắn về mốc

Dự án phân loại KL grade 0–4 từ knee MRI DESS 3D bằng PEFT trên frozen ViT. Đợt này có hai việc:

1. Dùng đúng kiến trúc 3DINO tốt nhất hiện tại làm anchor để quét năm ảnh hưởng của DA-VPT.
2. Chạy lại inference cho **cả `best_acc.pt` và `best_kappa.pt`** của mọi run đã có weight, lưu đầy đủ
   artifact riêng cho từng checkpoint, đặc biệt là confusion matrix.

Mốc cần dùng là:

```text
native 3DINO ViT-L/24 blocks
+ đúng v3-legacy pre/post adapters
+ learned weighted-sum DenseBus, full history W24
+ focal gamma 1.2
= 66.75% test Accuracy / 82.32% QWK / 89.05% macro AUC
```

Artifact gốc:

```text
output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/
  v3_3dino_decision4/dino_v3_w24_focal/
```

Đây là **mốc 3DINO/PEFT có Accuracy cao nhất hiện tại**. Không được viết rằng nó cao nhất toàn bảng:
DenseNet121 full fine-tuning đang đạt 67.91% Accuracy. Cũng không được dùng các run `v3_3dino_*` cũ trong
`v3_targeted_ablation`, vì chúng thực tế chạy v4-core và đã bị đánh dấu `INVALID`.

## 1. Source of truth và ràng buộc kiến trúc

Khi tài liệu mâu thuẫn, ưu tiên command/meta/log/output thật, sau đó `code/PROTOCOL.md`, live table, source
entrypoint và cuối cùng mới đến docs lịch sử.

Anchor đúng nằm ở:

- entrypoint: `code/baselines/densetransformer_3dino/train.py`;
- model: `code/baselines/densetransformer_3dino/src/model.py`;
- adapter legacy được lấy từ `code/baselines/densetransformer/src/model.py`;
- train/eval harness: `code/baselines/common/`.

**Không chạy sweep này bằng `eviko_conv`**. Phần raw deep prompt + semantic ML tối thiểu đã được port từ
`densetransformer` sang wrapper `densetransformer_3dino`; adapter core, backbone và task loss của anchor vẫn
giữ nguyên ngoài các knob được nêu dưới đây.

Giữ nguyên các bất biến của anchor:

```text
dense_mix=weighted_sum
window=0                 # sentinel: dùng full detected depth = 24, không phải tắt dense
conv_dim=16
dropout_adapter=0.3
dense_token_scope=all    # gồm CLS như v3 legacy
legacy two-stage down
single Conv3D k3
pre=conv+channel attention
post=conv+spatial attention
post-dropout bus tap
frozen native 3DINO backbone
CLS classification head
```

Việc thêm prompt phải được khởi tạo **sau** khi đã dựng adapters, DenseBus weights và head để seed 42 tạo
shared parameters giống anchor cũ. Phải có test so hash/tensor ban đầu của mọi shared trainable parameter
giữa `prompt_mode=none` và `prompt_mode=davpt`.

## 2. Năm factor cần quét và định nghĩa chính xác

### F1 — hệ số ML loss

Quét một hệ số chung:

```text
c ∈ {0.025, 0.050, 0.075}
ml_beta   = c
ml_lambda = c
```

Nghĩa là cả patch term và CLS term đều bật với cùng hệ số. Không diễn giải sweep này là đã tách riêng tác
dụng patch/CLS. Giữ `ml_pool=mean` để mỗi MRI đóng góp một patch representation ở mỗi guided layer; không
dùng `tokens`, vì 1.000 token lặp cùng patient label không tăng patient/class diversity.

### F2 — Focal task loss có/không cập nhật prompt

Thêm flag rõ nghĩa, ví dụ:

```text
--task_grad_to_prompt on|off
```

- `on`: prompt nhận gradient từ `L_focal + L_ML` như graph thông thường.
- `off`: prompt parameters chỉ nhận gradient từ `L_ML`; focal vẫn cập nhật adapters, DenseBus và head.

Không được hiện thực `off` bằng cách detach toàn bộ feature hoặc freeze adapters. Cách đúng là gradient
surgery ở train step:

1. backward `L_focal` với `retain_graph=True`;
2. đặt gradient của **riêng raw-prompt parameters** về `None/0`;
3. backward `L_ML`;
4. clip gradient một lần rồi optimizer step một lần.

Như vậy ML feature path vẫn có thể cập nhật adapters, còn prompt không nhận task gradient. Phải log riêng
`L_focal`, `L_ML_patch`, `L_ML_cls`, tổng loss và prompt gradient norm của từng nguồn trên ít nhất batch đầu
mỗi epoch.

### F3 — prompt cuối có/không đi trực tiếp vào classification head

Thêm flag, ví dụ:

```text
--last_prompt_to_head on|off
```

Test factor này ở `num_prompts=5`. Khi `on`, giữ output của năm prompt token tại block cuối, nối token-wise
sau CLS thành `[CLS; P1; ...; P5]`, rồi **mean-pool sáu token về một vector D** trước cùng head `Linear(D,5)`.
Khi `off`, dùng CLS như anchor. Định nghĩa này giữ kích thước và số parameter của head không đổi, tránh biến
head test thành một capacity test. Prompt của các block trước vẫn bị bỏ sau MHSA như VPT-Deep.

Khi quét số prompt ở F5, cùng quy tắc trở thành mean `[CLS; P1; ...; PM]`; không hard-code năm token trong
implementation.

### F4 — số layer sâu được áp ML loss

Quét chính xác số block cuối:

```text
ml_last_n ∈ {1, 3, 6, 9}
```

Thêm một flag integer `--ml_last_n`; không suy diễn bằng tên `deep_quarter/deep_third`, dù trên depth 24 một
vài tên tình cờ trùng. ML loss là trung bình trên các guided layers như code hiện tại, để tăng số layer không
tự động nhân tổng scale loss.

### F5 — số prompt

Quét tổng prompt token mỗi layer:

```text
num_prompts ∈ {3, 5, 10}
```

Vì chỉ có năm KL classes, mapping phải được định nghĩa như sau:

- M=3: ba guided prompts, k-means/mapping gom năm class thành ba nhóm;
- M=5: năm guided prompts, một prompt/grade;
- M=10: năm guided prompts + năm **unguided supplemental prompts**. Chỉ năm prompt đầu tham gia proxy ML;
  cả mười prompt đều đi vào MHSA và, nếu F3=`on`, vào head pooling.

Không được ép mười prompt thành mười class proxies hoặc sao chép class label tùy ý. Cần tách
`num_prompts` và `guided_prompts`; bỏ assert cũ `num_prompts <= num_classes`, nhưng giữ
`guided_prompts <= min(num_prompts, num_classes)`.

## 3. Thiết kế ban đầu và kế hoạch run đang thi hành

Full factorial cần `3×2×2×4×3 = 144` run và không phù hợp. Thiết kế gốc dùng sweep tuần tự 13 run; trong lúc
thực thi, người dùng đã bỏ M10 và thêm nhánh joint G, G4 cùng quan sát split-weight H1. Cơ sở và lịch sử
quyết định được gom tại `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`; mục này chỉ ghi cấu hình thực tế.

Ký hiệu mặc định đầu sweep:

```text
M=5, guided=5, ml_last_n=1, task_grad_to_prompt=on,
last_prompt_to_head=off, ml_pool=mean, beta=lambda=c
```

### Gate 0 — control prompt

| ID | Cấu hình | Mục đích |
|---|---|---|
| `A0_anchor_w24_focal` | không prompt, không ML | reuse run decision-4 đã có; không train lại trước sweep |
| `A1_raw_m5` | M5, ML off, task→prompt on, head off | đo riêng chi phí/lợi ích của prompt insertion |

### Gate 1 — ML coefficient

| ID | c | Các factor khác |
|---|---:|---|
| `B1_c025` | .025 | mặc định đầu sweep |
| `B2_c050` | .050 | mặc định đầu sweep |
| `B3_c075` | .075 | mặc định đầu sweep |

Ba run B quét hệ số trên cùng cấu hình mặc định. `A1_raw_m5` là control để tách raw VPT khỏi ML guidance.

### Gate 2 — chặn focal gradient vào prompt

| ID | Cấu hình |
|---|---|
| reuse winner B | `task_grad_to_prompt=on` |
| `C1_taskgrad_off` | cùng `c*`, nhưng `task_grad_to_prompt=off` |

`C1` chỉ thay đổi đường task-gradient tới prompt.

### Gate 3 — đưa prompt cuối vào head

| ID | Cấu hình |
|---|---|
| reuse winner C/B | `last_prompt_to_head=off` |
| `D1_headprompt_on` | cùng `c*`, `task_grad*`, nhưng head prompt=`on` |

`D1` chỉ bật đường prompt cuối tới head.

### Gate 4 — guided depth

| ID | ml_last_n |
|---|---:|
| reuse winner D/C/B | 1 |
| `E1_ml_last3` | 3 |
| `E2_ml_last6` | 6 |
| `E3_ml_last9` | 9 |

E1–E3 lần lượt mở rộng metric loss sang 3/6/9 block cuối.

### Gate 5 — prompt count

| ID | total/guided prompts |
|---|---:|
| `F1_prompt3` | 3/3 |
| reuse winner E/D/C/B | 5/5 |
| `F2_prompt10` | **đã bỏ theo yêu cầu người dùng; không chạy** |

### Nhánh joint G và split-weight probe H

| ID | Cấu hình |
|---|---|
| `G1_joint_c025` | M3/guided3, c=.025, task-grad on, head on, `ml_last_n=3` |
| `G2_joint_c050` | như G1, c=.050 |
| `G3_joint_c075` | như G1, c=.075 |
| `G4_joint_winner_m5` | copy G2 c=.05/.05, đổi M3→M5/guided5 |
| `H1_final_winner_beta100_lambda020` | copy kiến trúc thắng G2/G4, B8, đổi beta=.10/lambda=.02 |

Tổng hiện hành là 15 run B8 mới và anchor reuse. G5 head-off bị bỏ trước khi chạy; chuỗi cuối là `G4 -> H1` và mọi run đều B8.

## 4. Diagnostic và artifact bắt buộc cho sweep

Cơ sở quyết định và checkpoint được mô tả duy nhất trong `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`. Mỗi run
phải giữ đủ:

- Accuracy, QWK, macro F1, MAE và off-by-one;
- loss diagnostics: focal, raw/weighted patch ML, raw/weighted CLS ML;
- gradient diagnostics: norm task→prompt, ML→prompt, ML→adapter;
- per-class recall, đặc biệt KL1 và KL4;
- thời gian/epoch, trainable params và peak allocated VRAM.

Phải sinh prediction vector cho mọi run để làm paired McNemar/bootstrap với anchor trên cùng 1.636 test
subjects. Một seed chỉ là screening signal; p-value trên fixed test set không thay thế variance qua seed.

### 4.1 Artifact diễn giải bắt buộc cho **mọi run M5** (test-only)

Mọi candidate **M5/guided5** phải export semantic cosine alignment I3. Candidate M5 dùng
`concat-all-prompts` nhận đúng thứ tự `[CLS; P0; ...; P4]` của **block cuối** và có kích thước đầu vào
`6D`; chúng phải export thêm I1 và I2. M5 `head-off` không có đường prompt → head nên I1/I2 được ghi
`not_applicable`, không thay bằng một phép đo khác rồi đặt cùng tên. Vì vậy ba artifact dưới đây không
nhất thiết cùng áp dụng cho một M5 head-off, nhưng toàn bộ tập M5 phải giữ I3 và mọi M5 concat phải giữ
đủ I1--I3.

Ba artifact dưới đây là yêu cầu bắt buộc của checkpoint được chọn **trước bằng validation**.
Chúng không được sinh cho toàn bộ candidates rồi dùng test để chọn kiến trúc, số prompt, layer hoặc
`beta/lambda`. Có thể chạy trên validation để kiểm thử implementation; số đưa vào báo cáo khoa học chỉ
được tính một lần trên test checkpoint đã chốt của từng run M5.

Mọi artifact phải ghi: checkpoint hash, config hash, split, seed, `M`, mapping `prompt_class_mask`, thứ tự
token của concat, và danh sách subject ID. Lưu prediction/embedding theo subject để bootstrap theo bệnh nhân.

#### I1 — prompt-to-logit contribution matrix

Với head concat `z = W[ h_CLS ; h_{P0}; ... ; h_{P(M-1)} ] + b`, tách contribution không có bias:

\[
a_{i,j,c}=W_{c,P_j}h_{i,P_j}.
\]

Tạo ma trận `(M, C)` theo class thật:

\[
A_{j,c}=\frac{1}{|D_c|}\sum_{i:y_i=c}a_{i,j,c}.
\]

Lưu `test_prompt_logit_contribution.csv` (prompt, true_class, mean, bootstrap-95% CI) và
`test_prompt_logit_contribution.npz` (subject-wise `a`, labels, logits, predicted labels). Với M5/C5,
heatmap 5×5 được kỳ vọng có diagonal mạnh nếu prompt `Pj` đóng góp trực tiếp cho logit KL`j`; đây là
descriptive evidence, không phải tiêu chí chọn checkpoint.

#### I2 — leave-one-prompt-out recall drop

Từ **cùng một** final forward, cache `h_CLS`, tất cả `h_Pj` và logits full. Không chạy lại backbone;
với từng `j`, chỉ zero block input `h_Pj` của concat head rồi tính lại logits. Báo cáo:

\[
\Delta R_{j,c}=R_c^{full}-R_c^{-P_j}.
\]

Lưu `test_prompt_ablation.csv` gồm recall full/ablated, `DeltaRecall`, accuracy/QWK đầy đủ và ablated
prediction vector; lưu tensor trong `test_prompt_ablation.npz`. Bảng `(M,C)` này là kiểm tra counterfactual
readout: nếu `Pj` thực sự cần cho KL`j`, bỏ nó nên làm recall KL`j` giảm nổi bật. Đây chỉ ablate đường vào
head; không được diễn giải là đã xóa ảnh hưởng của prompt `Pj` trong attention của các block.

#### I3 — semantic cosine alignment matrix

Ở từng metric-guided layer, export proxy query `q_j` đúng tensor dùng trong metric loss, feature CLS sau
MHSA và mean patch feature sau MHSA. Từ test set, lập prototype per-class:

\[
\mu_c^{CLS}=\operatorname{normalize}\left(\frac{1}{|D_c|}\sum_{i:y_i=c}f^{CLS}_i\right),
\qquad
S^{CLS}_{j,c}=\cos(q_j,\mu_c^{CLS}),
\]

và làm tương tự `S_patch` với mean patch feature. Average **sau khi tính cosine theo từng guided layer**;
không trộn feature của các layer chưa chuẩn hóa. Lưu `test_prompt_semantic_alignment.csv` với layer, source
(`cls|patch`), prompt, class, cosine, bootstrap-95% CI và margin; lưu `test_prompt_semantic_alignment.npz`
với feature/proxy subject-wise cần để tái bootstrap. Với M5 identity mapping, margin của prompt `j` là
`S[j,j] - mean(S[j,c != j])`; với M<C, positive set phải lấy từ `prompt_class_mask`, không giả định diagonal.

Ba artifact trả lời ba câu hỏi khác nhau: I3 prompt được metric guide gần class nào; I1 prompt đẩy logit
class nào; I2 prediction class nào phụ thuộc vào prompt đó. Không dùng MRI/attention heatmap như bằng chứng
semantic chính nếu chưa có ROI annotation độc lập và đánh giá từ chuyên gia.

## 5. Protocol bắt buộc — không được tự ý đổi

Mọi run screening giữ đúng protocol đã dùng cho decision-4:

| Trường | Giá trị bắt buộc |
|---|---|
| train/eval batch | **8 thật / 4**, không gradient accumulation |
| precision | BF16 AMP |
| workers | train 8, val/test 4 |
| seed | 42 |
| epochs / patience | 30 / 10 |
| optimizer | Adam, lr `1e-4`, weight decay 0 |
| scheduler | OneCycleLR, max `3e-4`, pct_start `.2`, div 10, final_div 1000, cosine |
| gradient clip | 1.0, sau khi đã cộng đúng các gradient source |
| task loss | focal gamma 1.2, baseline/common nhận probability |
| checkpoint/early stop | xem `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`; giữ cả hai best artifact |
| task | `--mode ordinal` = năm lớp 0–4, không phải ordinal loss |
| data/augment | giữ nguyên common loader và TorchIO transform |
| backbone | đúng native 3DINO checkpoint/hash trong `PROJECT_STATE.md` |

Run ML bắt buộc physical batch 8; không dùng accumulation vì Proxy-Anchor có tổng nằm trong log. Không đổi
sampler, augmentation, pool, adapter freeze, loss formulation hoặc checkpoint initialization giữa các run.
Mỗi run là fresh E1→E30; không fine-tune nối tiếp từ winner gate trước.

## 6. Kiểm chứng code trước launcher

Preflight đã PASS ngày 2026-08-03 và được giữ dưới `<sweep-root>/preflight/`. Coverage gồm:

1. `prompt_mode=off` cho output và shared-parameter init giống wrapper cũ.
2. Shape/gradient cho M=3,5,10; M10 có đúng 5 guided + 5 unguided.
3. `ml_last_n=1,3,6,9` cache đúng các block cuối và loss được average theo layer.
4. `task_grad_to_prompt=off`: focal gradient prompt bằng 0, ML gradient prompt khác 0; adapter/head vẫn có
   focal gradient.
5. `last_prompt_to_head=off` giữ CLS-only bit-compatible; `on` dùng `[CLS; prompts]` mean về D.
6. BF16 smoke B8, forward/backward hữu hạn; checkpoint save/load strict và resume smoke.
7. Chạy lại `python -m eviko_conv.tests.test_dense` để chắc thay đổi dùng chung không phá v4, nếu có import
   chung nào bị sửa.

Artifact gồm `unit_davpt_w24.log`, `shared_init.log`, `bf16_b8_smoke.log`, `bf16_b16_smoke.log`,
`regression_eviko_dense.log` và marker `PASS` chứa SHA256. Launcher từ chối chạy nếu marker bắt buộc không có.

## 7. Launcher nền hiện hành

Launcher đã triển khai:

```text
code/run_davpt_3dino_w24_sweep.sh
```

Yêu cầu launcher:

- gate tuần tự theo §3; chỉ chuyển gate sau khi run và updater của gate trước hoàn tất;
- resume-safe ở cấp run: skip run chỉ khi artifact hoàn tất và checkpoint/config hash khớp;
- dùng lock/PID file để không có hai master;
- mỗi run có command đầy đủ, source/data/pretrain hash và log riêng;
- mặc định `MAX_JOBS=2`; các gate cuối chạy tuần tự theo dependency;
- không dùng terminal/VS Code task làm process owner.

Launch hoàn toàn detached:

```bash
cd /network-volume/hungph-data/evk
nohup setsid bash code/run_davpt_3dino_w24_sweep.sh \
  > output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24/sweep.master.log \
  2>&1 < /dev/null &
echo $! > output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24/sweep.master.pid
```

Sau đó xác minh process đã tách session:

```bash
pid=$(cat output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24/sweep.master.pid)
ps -o pid,ppid,sid,pgid,stat,etimes,cmd -p "$pid"
```

Việc đóng VS Code, SSH hoặc máy cá nhân **không được làm chết launcher/training**. Không dùng background task
của chat harness. Launcher phải sống trên server bằng `nohup + setsid`; nếu server có user systemd ổn định,
`systemd-run --user` có thể dùng thay thế nhưng phải ghi unit name vào manifest.

## 8. Backfill inference và artifact cho cả hai checkpoint

Evaluator hậu kỳ đánh giá độc lập cả `best_acc.pt` và `best_kappa.pt`; root `test_evaluation/` legacy được
giữ nguyên, còn artifact mới nằm trong hai thư mục checkpoint riêng.

Tạo script tổng quát, ví dụ:

```text
code/backfill_dual_checkpoint_artifacts.py
```

Script phải duyệt mọi run dưới:

```text
output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/
```

và với mỗi checkpoint tồn tại, rebuild đúng model/config rồi tạo cấu trúc:

```text
<run>/test_evaluation/
  best_acc/
    test_metrics.json
    predictions.npz
    per_class.csv
    confusion.png
    checkpoint_manifest.json
  best_kappa/
    test_metrics.json
    predictions.npz
    per_class.csv
    confusion.png
    checkpoint_manifest.json
```

`confusion.png` phải gồm cả count và row-normalized matrix. `predictions.npz` phải có ít nhất labels,
predictions, full five-class probabilities và sample ID/path theo đúng test order. `test_metrics.json` phải
có Accuracy, QWK, macro AUC, macro F1, MAE, RMSE, off-by-one, ECE, per-class precision/recall/F1/support và
raw confusion matrix.

Yêu cầu an toàn/dữ liệu:

- read-only với checkpoint; không train, không sửa weight;
- không overwrite artifact legacy ở root `test_evaluation/`;
- atomic write qua thư mục/file tạm rồi rename;
- resume-safe: skip một checkpoint chỉ khi đủ manifest + metrics + predictions + confusion;
- `--dry-run`, `--force`, `--run <path>` và `--checkpoint best_acc|best_kappa|both`;
- eval batch 4, workers 4, BF16 giống protocol; không augment test;
- checkpoint trainable-only phải rebuild frozen backbone từ đúng pretrained path/hash;
- legacy checkpoint có semantic buffer mới có thể load `strict=False` chỉ khi danh sách missing/unexpected
  đã được allowlist; tuyệt đối không bỏ qua missing trainable parameter;
- ghi SHA256 checkpoint, source hash, command, timestamp và observed metric vào manifest;
- giải phóng model/GPU cache giữa run; chạy tuần tự một GPU job.

Validation bắt buộc trước khi coi backfill thành công:

1. Accuracy/QWK của `best_acc/` phải khớp `test_best_acc` cũ trong tolerance `1e-6` nếu artifact cũ có.
2. Accuracy/QWK của `best_kappa/` phải khớp `test_best_kappa` cũ.
3. `confusion.sum()` phải bằng 1.636 và row support phải khớp labels `[636,296,440,214,50]` ở split hiện tại.
4. `argmax(probs)` phải đúng bằng predictions đã lưu; macro AUC tính từ cùng probability vector.
5. Nếu mismatch, đánh dấu run `FAILED_BACKFILL`, giữ artifact tạm để debug và không cập nhật live table.

Sau khi script pass smoke trên một baseline-common run và một `eviko_conv` run, launch detached tương tự:

```bash
cd /network-volume/hungph-data/evk
nohup setsid /network-volume/hungph-data/mri_venv/bin/python \
  code/backfill_dual_checkpoint_artifacts.py --checkpoint both \
  > output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/backfill_dual_checkpoint.log \
  2>&1 < /dev/null &
```

Backfill nên chạy khi không có training GPU để tránh thay đổi execution condition của sweep. Sau khi hoàn
tất mới chạy `python code/update_hungph_results.py`; updater vẫn không được trộn metric giữa checkpoint.

## 9. Việc còn lại tại snapshot 2026-08-05

1. Để G3 chạy hết; helper reload sẽ thay master tại safe boundary.
2. Theo dõi chuỗi tự động G4 → H1; xác nhận H1 không overlap GPU với bất kỳ run nào.
3. Sau mỗi run, kiểm `meta.json`, hai best checkpoint, peak GPU, live Markdown và CSV.
4. `backfill_dual_checkpoint_artifacts.py` đã được triển khai; coordinator detached sẽ tự chạy sau H1 khi GPU rảnh.
5. Theo dõi progress JSON/log và xử lý mọi `FAILED_BACKFILL` trước khi chốt bảng.
6. Khi sweep và dual evaluation hoàn tất, chốt report paired-analysis và cập nhật status cuối trong provenance/PROJECT_STATE.

## 10. Những điều không được làm

- Không dùng v4-core để gọi là pure v3-legacy 3DINO.
- Không gọi four-microbatch accumulation là physical/effective B32 DA-VPT.
- Không đổi sampler/augmentation cùng ML factor.
- Không dùng M10 như mười class proxies cho năm classes.
- Không overwrite confusion/predictions best-acc khi tạo best-kappa artifact.
- Không xóa failed/partial/invalid run; giữ provenance và loại bằng status.
- Không chạy launcher phụ thuộc terminal, SSH, VS Code hoặc lifecycle của chat agent.
- Không kết luận causal từ chênh dưới khoảng 1 pp ở một seed; final claim cần multi-seed confirmation.

# DA-VPT 3DINO W24 — provenance quyết định và trạng thái thực thi

> Snapshot: **2026-08-05 UTC**. Đây là nơi duy nhất trong `docs/*.md` mô tả cơ sở chọn checkpoint và cấu
> hình của sweep DA-VPT hiện tại. Các file khác chỉ mô tả kiến trúc, protocol, artifact và trỏ về đây.

## 1. Source of truth

Khi nội dung dưới đây lệch với artifact, ưu tiên theo thứ tự:

1. `command.txt`, `launcher_factors.tsv`, `launcher_provenance.json`, `training_log.txt` và `meta.json` của run;
2. `decision.json` và `exploratory_test_decision.json` trong root sweep;
3. `code/run_davpt_3dino_w24_sweep.sh`;
4. tài liệu Markdown.

Root sweep:

```text
output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24/
```

Hai dòng quyết định được lưu tách biệt:

- `decision.json`: bốn gate ban đầu, chọn cấu hình bằng validation Accuracy; nếu nằm trong 0.2 điểm phần
  trăm so với Accuracy tốt nhất thì dùng validation QWK, sau đó thứ tự cấu hình đơn giản hơn.
- `exploratory_test_decision.json` cùng history append-only
  `exploratory_test_decision_history.jsonl`: nhánh hậu nghiệm từ Gate 5 trở đi, chọn cấu hình bằng test
  Accuracy cao nhất; chỉ khi Accuracy hòa chính xác mới dùng test QWK, sau đó thứ tự cấu hình đơn giản hơn.

Trong mỗi run, quá trình train/early-stop và checkpoint ứng viên vẫn dựa trên validation. Cả
`best_acc.pt` và `best_kappa.pt` đều được giữ; chưa xóa hoặc gộp hai loại checkpoint. Live table có quy tắc
hiển thị riêng và luôn ghi checkpoint đi kèm, nên không được trộn metric từ hai checkpoint.

## 2. Bất biến chung

Mọi run dùng native 3DINO ViT-L/24, v3-legacy exact adapters, full-history W24 learned weighted sum,
focal gamma 1.2, BF16, seed 42, train/eval batch 8/4, workers 8/4, 30 epoch, patience 10. DA-VPT dùng
`ml_pool=mean` và fresh training; không nối weight giữa các gate. Từ A1 đến G4 dùng
`ml_beta=ml_lambda=c`. Run H1 cuối tách hai hệ số: `ml_beta=.10`, `ml_lambda=.02`; trong yêu cầu người dùng,
hai tên tương ứng là `vpt_loss_weight` và `cls_loss_weight`.

Launcher cho phép tối đa hai run B8 đồng thời. Toàn bộ nhánh còn lại, kể cả H1, đều dùng train batch 8.

Semantic pre-pass không cần lặp lại nếu cache hợp lệ:

- M5 dùng mapping xác định sẵn nên bỏ qua pre-pass;
- M3 dùng cache theo fingerprint; G1–G3 cùng M3 tái sử dụng một cache;
- cache chỉ được tái sử dụng khi fingerprint cấu hình/dữ liệu/source khớp.

## 3. Quyết định đã hoàn tất

### Gate 0–4: chuỗi ban đầu

| Gate | Run được thử | Quyết định đã ghi |
|---|---|---|
| 0 — raw prompt | `A1_raw_m5` | control M5, ML off được hoàn tất |
| 1 — hệ số | `B1_c025`, `B2_c050`, `B3_c075` | `B1_c025` (`c=.025`) |
| 2 — task gradient | reuse B1, `C1_taskgrad_off` | giữ `task_grad_to_prompt=on` |
| 3 — prompt vào head | reuse B1, `D1_headprompt_on` | gate ban đầu giữ head off |
| 4 — guided depth | reuse B1, `E1_ml_last3`, `E2_ml_last6`, `E3_ml_last9` | giữ `ml_last_n=1` |

Các quyết định này nằm nguyên trong `decision.json`; không rewrite theo kết quả xuất hiện về sau.

### Gate 5: số prompt

- `F2_prompt10` bị loại khỏi kế hoạch theo yêu cầu người dùng ngày 2026-08-04; không có run M10.
- So sánh còn lại là `B1_c025` (M5) và `F1_prompt3` (M3).
- Nhánh hậu nghiệm chọn `F1_prompt3`: test Accuracy 66.565% so với 65.892% của B1 theo checkpoint được
  launcher dùng cho quyết định.
- Vì vậy G1–G3 dùng `num_prompts=guided_prompts=3`.

### Lý do cấu hình joint G

Ba factor quan sát được giữ để kiểm tra cùng nhau là:

- `task_grad_to_prompt=on`;
- `last_prompt_to_head=on`;
- `ml_last_n=3`;
- M3 từ Gate 5.

Sau đó quét lại toàn bộ ba hệ số, không chỉ hai hệ số “còn lại” của thiết kế cũ:

| Run | c | task grad | head | ML layers | prompts | Trạng thái tại snapshot |
|---|---:|---|---|---:|---:|---|
| `G1_joint_c025` | .025 | on | on | 3 | 3/3 | hoàn tất |
| `G2_joint_c050` | .050 | on | on | 3 | 3/3 | hoàn tất |
| `G3_joint_c075` | .075 | on | on | 3 | 3/3 | hoàn tất |

Kết quả: G1 test Accuracy 66.259%, G2 67.115%, G3 67.054%. Vì G2 có Accuracy cao nhất, Gate 6 hiện hành
chọn `G2_joint_c050`. Lần chạy orchestration trước từng chọn G3 do tie-band 0.2pp rồi ưu tiên QWK; quyết định
đó đã bị người dùng sửa, còn record cũ chỉ tồn tại trong history append-only.

## 4. Các quyết định đã lên lịch nhưng chưa hoàn tất

Chuỗi còn lại là cố định:

```text
Gate 6 giữ G2 theo Accuracy cao nhất
  -> G4 dùng đúng G2 nhưng đổi M3 thành M5; beta=lambda=.05
  -> Gate 7 chọn giữa G2 và G4
  -> H1 copy kiến trúc Gate 7, giữ B8, đổi beta=.10 và lambda=.02
```

Chi tiết:

- `G4_joint_winner_m5`: copy G2, giữ `ml_beta=ml_lambda=.05`, task-grad on, head on và `ml_last_n=3`; chỉ
  đổi sang M5/guided5.
- `G5_joint_winner_headoff` đã bị bỏ trước khi chạy để hoàn tất sweep trong thời hạn trả server.
- `H1_final_winner_beta100_lambda020`: copy nguyên kiến trúc thắng giữa G2/G4, giữ train/eval batch 8/4,
  rồi chỉ đổi `ml_beta=.10`, `ml_lambda=.02`. Run này được ghi `final_weight_probe.json` và không quay lại
  chọn kiến trúc.

Tổng kế hoạch hiện hành là **15 run B8 mới** (`A1` đến H1, không có F2/G5) và anchor `A0` được reuse. Artifact
G4/G5 c=.075 sai nhánh đã được rút khỏi `runs/` và chuyển vào `deleted_runs_20260805/`; chúng không xuất hiện
trong live table hoặc gate hiện hành.

## 5. Artifact và vận hành

- Launcher: `code/run_davpt_3dino_w24_sweep.sh`.
- Supervisor: `code/supervise_davpt_3dino_w24_sweep.sh`.
- Reload tại safe boundary: `code/reload_davpt_sweep_after_runs.sh`.
- Live updater/watcher: `code/update_hungph_results.py`, `code/watch_davpt_3dino_w24_results.sh`.
- Peak GPU được sampler của launcher ghi vào artifact run và được live updater đưa vào bảng/csv.
- Mỗi run chỉ được skip khi completion artifact và launcher-config hash cùng hợp lệ.
- Master/supervisor chạy detached. Chuỗi resume hiện hành là G4(.05/.05) → H1(.10/.02), tất cả B8.

## 6. Giới hạn diễn giải

Đây là screening một seed và nhánh G/H là quyết định hậu nghiệm sau khi đã xem kết quả. H1 chỉ quan sát tác
động của việc tách hai ML loss weight; không chứng minh causal effect nếu không có repeat/uncertainty analysis.

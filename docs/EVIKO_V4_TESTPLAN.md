# EViKO v4 — Lộ trình kiểm thử (TEST PLAN)

> Mục tiêu **không phải** vượt accuracy tuyệt đối (trần dataset ~QWK 0.81 / acc ~65–66% — nhiều kiến
> trúc cùng chạm). Mục tiêu là **chứng minh DenseBus đóng góp có kiểm soát, diễn giải được, độc lập với
> encoder** — đúng các trục làm paper v1 bị reject. Mốc SOTA nội bộ tham chiếu = **acc 65.71%**
> (xem đính chính đầu [HISTORY.md](HISTORY.md)).
>
> Ràng buộc: lõi dense (`config/adapters/dense` + test) KHÔNG đổi. Các flag/artifact dưới đây đã được
> wire sẵn trong `train.py` / `viz.py` (đợt này). Chạy tuần tự bằng [`code/run.sh`](code/run.sh).

## 0. Con số phải có (nếu thiếu, mọi kết luận vô nghĩa)

| Câu hỏi | Thí nghiệm | Vì sao |
|---|---|---|
| Encoder frozen **tự** đạt bao nhiêu? | **Linear probe** `--no_adapter` cho **mỗi** backbone | Mẫu số của delta. Nếu 3DINO frozen đã ~0.80 thì DenseBus gần như vô nghĩa |
| DenseBus thêm được bao nhiêu? | `full` − `linear-probe` (cùng backbone) | Đây LÀ contribution. Report **Δ**, không report số tuyệt đối |
| Cấu trúc W học được có giá trị? | `none` vs `adjacent` vs `full` | Nếu `full ≈ none` → chuyển story sang interpretability/param-efficiency |

## Chỉ số theo dõi
- **Chính:** QWK (khớp bài ordinal), acc (so mốc 65.71%). **Phụ:** MAE, off-by-one, ECE.
- **Chọn checkpoint theo QWK** (`--early_stop_metric kappa`) vì đó là metric report — run cũ chọn theo acc
  đã bỏ lỡ QWK 0.8148 ở E21 (xem [log.txt](log.txt)).
- Mỗi run ghi `meta.json` + `test_metrics.json` + hình vào `out_dir` riêng → `run.sh` gom thành bảng.

---

## Stage 0 — Sanity (1 lần, ~vài phút)
- `python -m eviko_conv.tests.test_dense` → 7 test lõi phải PASS (bất biến chưa vỡ sau khi thêm flag).
- 1 epoch smoke mỗi backbone để chắc pipeline chạy (không nạp pretrained cũng được).

## Stage 1 — BASELINE sàn (ưu tiên #1) ⭐
Linear probe, đóng băng toàn bộ, chỉ train head. **Đây là thí nghiệm quan trọng nhất.**
```
--no_adapter, mỗi backbone ∈ {vit_3dino, vit_base}, pool ∈ {cls, mean}
```
→ ra 2–4 số "sàn". So với các Stage sau để tính Δ(DenseBus).

## Stage 2 — Tái lập v4 hiện tại (mốc so)
Cấu hình đang chạy trong log: `full / weighted_sum / dp16 / focal / softmax / cls`, nhưng
**đổi 2 thứ**: `--early_stop_metric kappa` + báo cáo đủ artifact. Cho cả 3DINO và ViT-B.

## Stage 3 — Ablation cấu trúc DenseBus (bằng chứng contribution) ⭐
Một biến mỗi lần, giữ 3DINO + phần còn lại như Stage 2:
| Trục | Giá trị quét | Kỳ vọng để "thắng" |
|---|---|---|
| `--dense_mode` | none → adjacent → full | full ≥ adjacent > none (đơn điệu) |
| `--dense_mix` | weighted_sum vs concat(v3) | weighted_sum ≥ concat ở ít param hơn |
| `--dp` | 16 → 24 → 32 | bão hoà sớm = adapter đủ gọn |
| `--dense_W_init` | zeros vs favor_adjacent | kiểm tra độ nhạy khởi tạo |

## Stage 4 — Chống overfit (nhắm nhích trần val 1–2 điểm)
Log cũ overfit rõ (train 76% vs val 65%, val-loss tăng từ E16). Quét trên cấu hình tốt nhất Stage 3:
```
--weight_decay {0, 0.05, 0.1}   (>0 -> AdamW)
--head_dropout {0, 0.1, 0.3}
```

## Stage 5 — Loss/head khớp ordinal
```
--head corn --loss corn        (CORN, rank-consistent)   vs   focal(mặc định)
```
QWK/MAE là mục tiêu → ordinal loss có thể thắng dù acc không đổi.

## Stage 6 — Backbone-agnostic (validation + lá chắn pháp lý)
Lặp cấu hình thắng nhất trên ≥3 backbone: `vit_3dino`, `vit_base`(ImageNet-inflate), `vit_large`.
Bảng cuối: mỗi backbone 2 dòng (**linear-probe** vs **+DenseBus**) → cột **Δ** là thông điệp paper.

---

## Đọc kết quả (đối chiếu mốc)
- **Δ(DenseBus) lớn & đơn điệu theo dense_mode** trên nhiều backbone → contribution vững, đánh thẳng trục
  "marginal-gain". Đây là kịch bản muốn có.
- **Δ nhỏ (full ≈ none/linear-probe)** → convpass/DenseBus không đủ. Chuyển sang: (a) story
  interpretability W-heatmap + param-efficiency, hoặc (b) đổi hướng kiến trúc (xem mục "Ý tưởng đột phá"
  trong phần trao đổi + [ARCHITECTURE.md](ARCHITECTURE.md) mục E). **Không** cố ép số tuyệt đối vượt 65.71%
  bằng cách đổi encoder — đã chứng minh vô ích.

## Artifact mỗi run (viz.py tạo)
`confusion_matrix.png`, `reliability.png` (ECE), `dense_W_pre.png`/`dense_W_post.png` (heatmap W —
diễn giải cốt lõi), `predictions.csv`, `test_metrics.json` (acc/QWK/MAE/off1 + per-class + confusion).

## Lệnh lẻ (tham chiếu)
```bash
cd code
# linear probe baseline
python -m eviko_conv.train --backbone vit_3dino --pretrained_path <3dino.pth> \
       --no_adapter --early_stop_metric kappa --out_dir <OUT>/lp_3dino
# +DenseBus full
python -m eviko_conv.train --backbone vit_3dino --pretrained_path <3dino.pth> \
       --dense_mode full --early_stop_metric kappa --out_dir <OUT>/dense_3dino
# visualize 1 run
python -m eviko_conv.viz --out_dir <OUT>/dense_3dino
```
Tất cả gói trong [`code/run.sh`](code/run.sh) — sửa đường dẫn ở đầu file rồi `bash run.sh`.

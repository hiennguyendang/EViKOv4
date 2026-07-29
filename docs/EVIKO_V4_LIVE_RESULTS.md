# EViKO v4 — KẾT QUẢ SỐNG (LIVING DOC) 🔴 CẬP NHẬT LIÊN TỤC

> ## ⚠️ ĐỌC TRƯỚC — QUY TẮC BẢO TRÌ DOC NÀY
> **Đây là tài liệu SỐNG, phải cập nhật THEO THỜI GIAN THỰC.** Mỗi khi có kết quả run mới (một
> `test_metrics.json` mới xuất hiện, hoặc một epoch đáng chú ý), **PHẢI**:
> 1. Cập nhật **Bảng kết quả** (§3) — điền số cuối, đổi trạng thái `running→DONE`.
> 2. **Sửa lại phần Nhận xét** (§4) cho khớp số mới (nhất là kết luận Δ(DenseBus)).
> 3. Ghi mốc thời gian vào **Nhật ký cập nhật** (§6).
>
> **Các phiên chat sau: KHÔNG được quên file này.** Nó là nơi chốt "chúng ta đã sửa gì + kết quả +
> nhận xét". Điểm vào tổng vẫn là [EVIKO_SESSION_SUMMARY.md](EVIKO_SESSION_SUMMARY.md); file này là
> phần **kết quả động** đi kèm.
>
> **MỐC THAM CHIẾU CỐ ĐỊNH:** SOTA nội bộ v3 = **accuracy 65.71%** (QWK trần dataset ~0.81). Mọi so
> sánh đối chiếu mốc này. (Các số cũ 65.95… đã bỏ — xem [HISTORY.md](HISTORY.md).)

*Cập nhật lần cuối: 2026-07-09 (phiên thiết lập hạ tầng + chạy Stage 0/1/3).*

---

## 1. Mục tiêu (nhắc lại 1 dòng)
Không đua accuracy tuyệt đối (trần dataset ~65–66% acc / ~0.81 QWK, nhiều kiến trúc cùng chạm). Mục tiêu =
**chứng minh DenseBus đóng góp có kiểm soát, diễn giải được, độc lập encoder**. Metric chính **QWK**, phụ acc/MAE/off1/ECE.

## 2. 🔧 Chúng ta đã sửa/thêm gì (phiên này)

| # | Thay đổi | File | Ghi chú |
|---|---|---|---|
| 1 | **Sửa đường dẫn `run.sh`** từ hardcode `/network-volume/hieupt-data/...` → **tương đối, tính runtime** | `evk/code/run.sh` (chỉ khối path) | `WORKSPACE=$(dirname run.sh)/..`, `DATA=$WORKSPACE/../data`, `PRETRAINED=$WORKSPACE/../pretrained`, `ROOT=$WORKSPACE/output/eviko_v4_runs`. **Không** đụng logic/lõi. |
| 2 | **Phát hiện env đúng = `mri_venv`** | — | python hệ thống thiếu `torchio` → mọi run fail. PHẢI `source /network-volume/hungph-data/mri_venv/bin/activate` (torchio 0.21, numpy 1.26.4 <2 ✓, torch 2.3.1+cu121). GPU = H100 MIG **3g.40gb** (40 GB). |
| 3 | **Checkpoint 3DINO** đã tải về `pretrained/3dino_vit_weights.pth` (1.4 GB, gated HF AICONSlab/3DINO-ViT) | — | Dò kiến trúc: **ViT-L** dim=1024 depth=24 heads=16, LayerScale, patch 3D native 16³, pos 7³→nội suy 10³. Nạp sạch: `missing=0`, 16 unexpected = `dino_head.*` (drop đúng). PEFT **0.86%** param (2.65M/309M). |
| 4 | **Launcher SONG SONG** cho Stage 3 (thay vòng lặp tuần tự) | `scratchpad/par_stage3.sh` | Dùng ĐÚNG flag run.sh, resume-safe, **MAX=2 luồng** (trần VRAM: mỗi run 3DINO ~13 GB / 40 GB). Không sửa run.sh/lõi. |
| 5 | Vẫn thiếu: **ViT-L ImageNet** (chỉ Stage 6) | — | `pretrained/` chỉ có vit_base/small/tiny. Bỏ qua Stage 6 tới khi có. |
| 6 | **RESUME-from-checkpoint** (chống mất tiến độ khi bị kill/restart) | `engine.py` (lưu `last.pt` mỗi epoch: model+optimizer+scheduler+RNG, ghi atomic .tmp→rename), `train.py`/`run_config.py` (cờ `--resume`, mặc định TẮT) | Smoke-test PASS (train E1→kill→`--resume`→tiếp E2,E3→test_metrics). Launcher đã bật `--resume`. Bị kill giờ chỉ mất **≤1 epoch**. KHÔNG đụng lõi dense. |

**Ràng buộc giữ nguyên:** không đụng lõi dense (`config/adapters/dense.py` + 7 unit-test), mọi nâng cấp mặc-định-tắt.

## 3. 📊 BẢNG KẾT QUẢ (đối chiếu mốc v3 = acc 65.71%)

> Trạng thái: `DONE` = đã có `test_metrics.json` (số cuối, chọn theo QWK). `running Ex` = đang train, số là
> **val tạm** ở epoch E. `queued` = chờ slot. Cột **Δ** tính khi đủ cặp cùng backbone.

### 3a. Stage 1 — Linear-probe (sàn encoder, mẫu số của Δ)
| Run | Backbone | acc | QWK | MAE | off1 | Trạng thái |
|---|---|---|---|---|---|---|
| `s1_lp_vitb_cls` | ViT-B | **41.20%** | **0.3505** | 1.029 | 0.683 | ✅ DONE |
| `s1_lp_3dino_cls` | 3DINO ViT-L | **52.26%** | **0.6647** | 0.615 | 0.880 | ✅ DONE |
| `s1_lp_3dino_mean` | 3DINO ViT-L | **53.12%** | **0.6664** | 0.592 | 0.888 | ✅ DONE |

### 3b. Stage 3 — Ablation DenseBus + Tier-1 (backbone = 3DINO ViT-L)
| Run | Cấu hình | acc | QWK | MAE | off1 | Trạng thái |
|---|---|---|---|---|---|---|
| `s2_dense_3dino` | **full** / weighted_sum / dp16 (mốc "full") | 66.14% | 0.8207 | 0.398 | 0.941 | ✅ DONE |
| `s3_mode_none` | dense **none** | **66.75%** | **0.8322** | 0.378 | 0.955 | ✅ DONE |
| `s3_mode_adjacent` | dense **adjacent** | – | – | – | – | ⏳ queued |
| `s3_dp24` | full, dp24 | – | – | – | – | ⏳ queued |
| `s3_dp32` | full, dp32 | – | – | – | – | ⏳ queued |
| `s3_mix_concat` | full, mix=concat (v3) | – | – | – | – | ⏳ queued |
| `s3_Winit_adj` | full, W_init=favor_adjacent | – | – | – | – | ⏳ queued |
| `s3b_scale_learn` | full + E1 scaling `s` học được | – | – | – | – | ⏳ queued |
| `s3b_inln` | full + E2 Mona scaled-LN input | – | – | – | – | ⏳ queued |
| `s3b_ordinal` | full + E3 ordinal-CE loss | – | – | – | – | ⏳ queued |
| `s3b_multikernel` | full + E4 conv 3/5/7 | – | – | – | – | ⏳ queued |
| `s3b_factorized` | full + E5 factorized conv | – | – | – | – | ⏳ queued |
| `s3b_deep_half` | full + E6 adapter nửa tầng sâu | – | – | – | – | ⏳ queued |
| `s3b_combo` | full + E1+E2+E3 | – | – | – | – | ⏳ queued |

\* *số val tạm ở epoch đang chạy — CHƯA phải kết quả cuối. Sẽ thay bằng test khi DONE.*

**Cách làm mới bảng nhanh:** `source mri_venv && cd evk/code && bash run.sh zzz` → in bảng SUMMARY từ mọi
`test_metrics.json` (stage "zzz" không khớp gì nên chỉ chạy khối SUMMARY).

## 4. 🧠 NHẬN XÉT (sửa liên tục theo số mới)

**Kết quả TEST đã chốt (s2 full vs s3 none, 3DINO ViT-L, 1 seed):**
| | acc | QWK | MAE | off1 |
|---|---|---|---|---|
| `full` + DenseBus | 66.14% | 0.8207 | 0.398 | 0.941 |
| `none` (no bus) | **66.75%** | **0.8322** | **0.378** | **0.955** |
| **Δ = full − none** | −0.61 | **−0.0115** | +0.020 | −1.4 |

- **DenseBus KHÔNG kéo thêm (thực ra kém nhẹ) trên TEST** — `none` thắng cả 4 metric, nhưng chênh nhỏ (QWK
  −0.011, acc −0.6%) và **1 seed** → chưa chắc chắn thống kê, cần ≥3 seed. Đây là kịch bản "trần dataset" đã dự đoán.
- **Cả hai vượt v3 (65.71%)**: none 66.75% > full 66.14% > v3 65.71%. → **3DINO + ConvPass-adapter tự nó** (kể cả
  không bus) đã hơn v3; phần "hơn" đến từ backbone + adapter, **không** từ DenseBus.
- **Sàn cùng backbone (3DINO linear-probe):** `s1_lp_3dino_cls` QWK 0.6647 / `mean` 0.6664. → adapter (dù none)
  kéo QWK từ ~0.665 lên ~0.83 = **đóng góp của conv-adapter là thật & lớn**; chỉ riêng **cross-layer bus** là marginal.
- **Sàn ViT-B linear-probe:** acc 41.2% / QWK 0.35.

**→ Hệ quả story (Plan B, đã lường trước):** bán **conv-adapter + interpretability (W-heatmap) + param-efficiency**,
KHÔNG bán DenseBus bằng Δ tuyệt đối. Chờ `s3_mode_adjacent` để xem `none/adjacent/full` (đã có none+full).
Và các hướng **v4.x** (VPT context-aware, LoRA, tri-plane, freq-gate) là nguồn gain mới cần thử.

*(1 seed — coi là tín hiệu, không phải bằng chứng cuối. Multi-seed sẽ chốt.)*

## 5. ⏭️ Việc kế tiếp
- [ ] Hoàn tất `s2_dense_3dino` + `s3_mode_none` (E30) → điền test thật.
- [ ] Chạy `s1_lp_3dino_cls/mean` → có sàn 3DINO → tính **Δ(DenseBus) cùng backbone** (số chốt của paper).
- [ ] Chạy nốt ablation (`adjacent/dp/mix/W_init`) → kiểm `none<adjacent<full`.
- [ ] Chạy nhóm Tier-1 (`s3b_*`) → xem nâng cấp nào đẩy QWK.
- [ ] (tùy) tải ViT-L ImageNet cho Stage 6 backbone-agnostic.
- [ ] Đọc `dense_W_*.png` mỗi run full để kể chuyện interpretability.
- [ ] 🧩 **CA-VPT** (Context-Aware Visual Prompting trên ConvPass) — spec đã xong ở
  [EVIKO_V4_VPT_DESIGN.md](EVIKO_V4_VPT_DESIGN.md), bàn giao Fable implement. Ma trận `s3c_vpt_*` (densebus/
  local/both/static) so với `s2_dense_3dino`. Chưa code (theo yêu cầu chỉ bàn thiết kế).

## ⚙️ Ghi chú vận hành (QUAN TRỌNG cho phiên sau)
- **Chạy tách rời khỏi Claude:** phóng launcher bằng `setsid bash <script> >log 2>&1 </dev/null &` →
  tiến trình có **PPID=1 (init)**, sống sót khi Claude/VS Code server restart. **Đừng** dùng background-task
  của harness cho job dài (teardown sẽ giết). Scripts: `scratchpad/par_stage3.sh` (Stage-3, MAX=2 luồng nặng),
  `scratchpad/par_lp.sh` (LP cls→mean, slot 3). Tổng **3 session** (2 nặng ~13GB + 1 LP ~2.8GB ≈ 29/40 GB).
- **✅ ĐÃ CÓ resume (từ 2026-07-09):** `engine.py` lưu `last.pt` mỗi epoch (model+optimizer+scheduler+RNG,
  atomic). Chạy với `--resume` → nếu có `last.pt` thì tiếp từ epoch dang dở. Launcher đã bật sẵn. Bị kill/
  restart giờ chỉ mất **≤1 epoch** (trước đây mất cả run). Mặc định `--resume` TẮT nên hành vi cũ không đổi.
  Vẫn giữ resume-safe mức run ("skip nếu có `test_metrics.json`").

## 6. 📝 NHẬT KÝ CẬP NHẬT
- **2026-07-09:** Tạo doc. Sửa path run.sh, xác định env mri_venv, tải 3DINO (ViT-L). Stage 0 PASS 7/7.
  Stage 1 ViT-B LP **DONE** (acc 41.2% / QWK 0.35). Khởi động Stage 3 song song (MAX=2): `s2_dense_3dino`
  + `s3_mode_none` tới E5. **Chạy ngay `s1_lp_3dino_cls/mean`** (LP nhẹ ~2.8 GB/run) song song → **4 luồng
  đồng thời, VRAM 31.7/40 GB, 0 OOM.** LP-3DINO là mẫu số Δ cùng backbone cho `s2_dense_3dino`.
  Sau đó theo yêu cầu **hạ về 3 session** (GPU-bound: 1 MIG instance chia SM, ~2–3 luồng là sweet-spot):
  dừng `s1_lp_3dino_mean` ở ranh giới E3 (giữ `cls` vì khớp pool của Δ). `mean` sẽ rerun khi có slot.
- **2026-07-09 (chiều):** ⚠️ **Claude/VS Code server restart → giết SẠCH mọi tiến trình train** (harness
  teardown; tiến trình khi đó là con của cây Claude). Tiến độ mất: `cls`→E20, `s2`→E11, `s3_none`→E12
  (không resume được → mất). **Khởi động lại 3 session bằng `setsid` (PPID=1, tách khỏi Claude)** → lần sau
  restart Claude sẽ KHÔNG chết. Tất cả bắt đầu lại từ E1. `s1_lp_vitb_cls` vẫn DONE (không đụng).
- **2026-07-09 (chiều, tiếp):** ➕ **Thêm RESUME** (engine/train/run_config) sau khi mất 4h vì restart. Smoke
  PASS. **Restart lại 3 session lần cuối** với `--resume` bật (bắt đầu E1 vì chưa có `last.pt`) → từ giờ bị
  kill chỉ mất ≤1 epoch. 3 session: `s1_lp_3dino_cls` (LP) + `s2_dense_3dino` (full) + `s3_mode_none`.

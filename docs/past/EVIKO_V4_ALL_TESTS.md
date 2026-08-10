# EViKO v4 — TOÀN BỘ THÍ NGHIỆM (xếp theo mức "promising", từ đầu đến cuối)

> Liệt kê **mọi** test v4: có bao nhiêu, test cái gì, **thứ tự chạy** (promising lên trên), **file nào chạy**,
> **cách chạy**. Xếp hạng dựa trên kết quả đã có (xem [EVIKO_V4_LIVE_RESULTS.md](EVIKO_V4_LIVE_RESULTS.md)):
> DenseBus **marginal** (full≈none, cả 2 đã vượt v3 65.71%); đóng góp thật đến từ **conv-adapter + backbone**;
> gần **trần dataset ~0.83 QWK**. ⇒ ưu tiên cái **đẩy QWK/MAE (ordinal), story mới (VPT context-aware),
> chống overfit (đã chẩn đoán), hoặc story mạnh (param-efficiency / few-shot)** — tránh grab-bag combo.

## 0. Tổng quan số lượng
| Nhóm | File | Số run | Trạng thái |
|---|---|---|---|
| Stage 0 (unit-test) | `run.sh 0` | 7 test | ✅ PASS |
| Stage 1 (linear-probe sàn) | `run.sh 1` | 3 | ✅ DONE |
| Stage 2 (full mốc) | `run.sh 2` | 2 (3dino ✅, vitb ⏳) | 1/2 |
| Stage 3 (ablation DenseBus + Tier-1) | `par_stage3.sh` / `run.sh 3` | 14 (2 ✅, 12 còn) | 2/14 |
| Stage 4 (chống overfit) | `run.sh 4` | 3 | ⏳ |
| Stage 5 (CORN ordinal) | `run.sh 5` | 1 | ⏳ |
| Stage 6 (backbone-agnostic ViT-L) | `run.sh 6` | 2 | ⛔ **BLOCKED** (thiếu vit_large ckpt) |
| v4.x (Tier-2/3 + VPT) | `run_v4x.sh` | 28 | ⏳ |
| Post-hoc (ensemble, quantize) | `ext.ensemble` / `ext.quantize` | 2 phân tích | ⏳ (sau khi có best.pt) |

**✅ ĐÃ XONG (5 run):** `s1_lp_vitb_cls` (41.20/0.3505) · `s1_lp_3dino_cls` (52.26/0.6647) ·
`s1_lp_3dino_mean` (53.12/0.6664) · `s2_dense_3dino` full (66.14/0.8207) · `s3_mode_none` (66.75/0.8322).
**Còn lại để chạy: ~44 run** (12 S3 + 3 S4 + 1 S5 + 28 v4x; S6 blocked) + 2 post-hoc.

---

## 1. ⭐ THỨ TỰ CHẠY THEO PROMISE (chạy trên xuống)
> Cách chạy tất cả theo đúng thứ tự này: **`bash run_ranked.sh 2`** (xem §3). Hoặc chạy lẻ (§4).
> Mỗi run = baseline `full/weighted_sum/dp16` + thay đổi (trừ khi ghi khác). Backbone 3DINO ViT-L, 30 epoch.

### TIER S — cao nhất (EV lớn / rẻ / story mạnh) — chạy TRƯỚC
| # | Run | Test cái gì | Vì sao promising | Flags |
|---|---|---|---|---|
| 1 | `s3b_ordinal` | **ordinal-CE loss** thay focal | đẩy **thẳng QWK/MAE** (metric report), research thắng trên KL-grade, ~0 param | `--loss ordinal_ce` |
| 2 | `v4x_vpt_densebus` ⭐ | **VPT context-aware** (prompt sinh từ DenseBus) | cơ chế MỚI + story "đưa VPT lại"; đóng góp dù gain nhỏ | `--use_vpt --vpt_ctx densebus` |
| 3 | `v4x_vpt_static` ⭐ | VPT **tĩnh** (đóng băng W_gen) | **cô lập** giá trị "context-aware" = so với #2 → ablation sạch, publishable | `--use_vpt --vpt_ctx local --vpt_static` |
| 4 | `s4_wd05` | **weight-decay 0.05** (AdamW) | đã chẩn đoán **overfit rõ** (train76/val65, Adam no-wd) → nhắm thẳng | `--weight_decay 0.05` |
| 5 | `s4_wd05_drop1` | wd + **head-dropout 0.1** | chống overfit mạnh hơn | `--weight_decay 0.05 --head_dropout 0.1` |
| 6 | `s3_mode_adjacent` | bus **adjacent** | **hoàn tất** bộ 3 `none/adjacent/full` (đã có none+full) → figure ablation lõi | `--dense_mode adjacent` |

### TIER A — medium-high
| # | Run | Test cái gì | Vì sao | Flags |
|---|---|---|---|---|
| 7 | `v4x_lora_qv_r4` | **LoRA Q/V** ⊕ conv (hybrid) | inductive-bias khác (MeLo mạnh trên ViT y tế) | `--use_lora --lora_rank 4` |
| 8 | `v4x_lora_only` | **LoRA thuần** (no conv-adapter) | tách: LoRA đơn vs hybrid vs conv đơn | `--no_adapter --use_lora --lora_rank 8` |
| 9 | `v4x_vpt_local` | VPT context = layer hiện tại | so nguồn context (local vs densebus) | `--use_vpt --vpt_ctx local` |
| 10 | `v4x_vpt_both` | VPT context = local+densebus | nguồn context gộp có hơn? | `--use_vpt --vpt_ctx both` |
| 11 | `s5_corn_3dino` | **CORN** head+loss ordinal | cách khác đẩy QWK (rank-consistent) | `--head corn --loss corn` |
| 12 | `v4x_arc` | **ARC** share down/up | **param-efficiency** (6.5K vs 38K) — story khi bus marginal | `--adapter_variant arc` |
| 13 | `s3b_combo` | E1+E2+E3 (scale+LN+ordinal) | gộp 3 quick-win rẻ | `--adapter_scale_learn --adapter_in_ln --loss ordinal_ce` |

### TIER B — medium (novelty / completeness / cheap-story)
| # | Run | Test | Flags |
|---|---|---|---|
| 14 | `v4x_triplane_ord` | tri-plane global (anisotropy) + ordinal | `--conv_extra triplane --loss ordinal_ce` |
| 15 | `v4x_freqgate_ord` | freq-gate (DCT, dấu hiệu KL) + ordinal | `--conv_extra freqgate --loss ordinal_ce` |
| 16 | `s4_drop3` | head-dropout 0.3 | `--head_dropout 0.3` |
| 17 | `v4x_lora_qv_r8`, `v4x_lora_qkv_r4` | LoRA rank/target sweep | `--use_lora --lora_rank 8` / `--lora_targets q,k,v` |
| 18 | `v4x_arc_scale`, `v4x_arc_dp32` | ARC + scale / dp32 | `--adapter_variant arc [--adapter_scale_learn / --dp 32]` |
| 19 | `v4x_triplane`, `v4x_freqgate` | tri-plane / freq-gate (không ordinal) | `--conv_extra triplane / freqgate` |
| 20 | `v4x_fewshot_{full,lp}_k{1,5,10}` (6 run) | **few-shot protocol** (đánh trục "validation mỏng") | `--kshot 1/5/10 [--no_adapter]` |

### TIER C — thấp (completeness / hyperparam sweep / footnote)
| # | Run | Test | Flags |
|---|---|---|---|
| 21 | `s3b_scale_learn` (E1), `s3b_inln` (E2) | scaling s / Mona LN riêng lẻ | `--adapter_scale_learn` / `--adapter_in_ln` |
| 22 | `s3_mix_concat` | fusion **kiểu v3** (concat) vs weighted-sum | `--dense_mix concat` |
| 23 | `s3_dp24`, `s3_dp32` | bottleneck 24/32 (bus marginal → thấp) | `--dp 24` / `--dp 32` |
| 24 | `s3_Winit_adj` | W init favor_adjacent | `--dense_W_init favor_adjacent` |
| 25 | `s3b_multikernel` (E4), `s3b_factorized` (E5), `s3b_deep_half` (E6) | tinh chỉnh conv/placement | `--conv_mode multikernel` / `--conv_factorized` / `--adapter_layers deep_half` |
| 26 | `v4x_vpt_mean/noshare/M2/M10` | VPT hyperparam (pool/share/M) — chạy sau khi VPT lõi hứa hẹn | `--vpt_pool mean` / `--no_vpt_share_up` / `--vpt_len 2` / `--vpt_len 10` |
| 27 | `v4x_combo_vpt_lora`, `v4x_combo_vpt_triplane`, `v4x_combo_all` | **combo** (chỉ để lấy headline number) | ⚠️ grab-bag — chạy cuối, story yếu |
| ⛔ | `s6_lp_vitl`, `s6_dense_vitl` | backbone-agnostic ViT-L | **BLOCKED**: thiếu `vit_large` ckpt |

### Post-hoc (không train, sau khi có best.pt)
- **M5 ensemble** — trung bình xác suất các run khác bias (conv/LoRA/VPT): `python -m eviko_conv.ext.ensemble --runs ... --out ...`
- **A3 quantize 1-bit** — nén adapter, story efficiency: `python -m eviko_conv.ext.quantize --out_dir <run> --bits 1`

---

## 2. Test cái gì — theo nhóm (ý nghĩa khoa học)
- **Stage 0** = 7 unit-test lõi dense (reparam, identity-at-init, shapes, param-count, W-heatmap, sparsify, adjacent-trim).
- **Stage 1** = linear-probe = **sàn encoder** (mẫu số của Δ): 3DINO 0.665 QWK, ViT-B 0.35.
- **Stage 2** = full DenseBus = **mốc "full"**.
- **Stage 3** = ablation **cấu trúc DenseBus** (`none/adjacent/full`, mix, dp, W-init) + **Tier-1 adapter** (`s3b_*` E1–E6).
- **Stage 4** = **chống overfit** (weight-decay, head-dropout) — nhắm trần val.
- **Stage 5** = **CORN** ordinal head/loss — khớp QWK.
- **Stage 6** = **≥3 backbone** (ViT-L) — validation + lá chắn pháp lý *(blocked: thiếu ckpt)*.
- **v4.x** = nâng cấp mới (chi tiết [EVIKO_V4X_UPGRADES.md](EVIKO_V4X_UPGRADES.md)): ARC (param-eff), LoRA (hybrid),
  tri-plane (anisotropy), freq-gate (tần số), **VPT context-aware** (spec [EVIKO_V4_VPT_DESIGN.md](EVIKO_V4_VPT_DESIGN.md)),
  few-shot, ensemble, quantize.

---

## 3. Cách chạy — file & lệnh

### Chạy TẤT CẢ theo thứ tự promise (khuyến nghị)
```bash
cd evk/code
setsid bash run_ranked.sh 2 > ../output/ranked.master.log 2>&1 < /dev/null &   # detached, MAX=2 luồng
# hoặc foreground: bash run_ranked.sh 2
```
`run_ranked.sh` = launcher hợp nhất, chạy 44 run còn lại **đúng thứ tự §1**, **resume-safe** (skip nếu có
`test_metrics.json`), engine **2-best** (best_acc.pt + best_kappa.pt), checkpoint nhỏ (~10–40 MB).

### Chạy theo launcher gốc (nếu muốn từng nhóm)
```bash
cd evk/code
bash run.sh 0            # unit-test lõi (phải PASS trước)
bash run.sh 1 2 3 4 5    # Stage tuần tự (run.sh, không song song)
bash par_stage3.sh 2     # RIÊNG Stage-3 song song MAX=2 (resume, 2-best)
bash run_v4x.sh 2        # RIÊNG v4.x song song MAX=2   (MODE=smoke bash run_v4x.sh -> 1 epoch/kshot2 kiểm nhanh)
```

### Chạy 1 run lẻ (mẫu)
```bash
source /network-volume/hungph-data/mri_venv/bin/activate   # BẮT BUỘC (torchio)
cd evk/code
python -m eviko_conv.train --backbone vit_3dino \
   --pretrained_path ../../pretrained/3dino_vit_weights.pth \
   --csv_path ../../data/unified_xray_mri_label.csv \
   --data_root ../../data/SAG_3D_DESS_v2_full/MRI_Numpy/ \
   --out_dir ../output/eviko_v4_runs/<TÊN> --epochs 30 --train_bs 4 --num_workers 12 \
   --early_stop_metric kappa --resume  --dense_mode full  <FLAGS-CỦA-RUN>
python -m eviko_conv.viz --out_dir ../output/eviko_v4_runs/<TÊN> --csv_path ../../data/... --data_root ../../data/...
```

### Xem bảng tổng bất cứ lúc nào
```bash
source mri_venv && cd evk/code && bash run.sh zzz     # in SUMMARY từ mọi test_metrics.json
```

---

## 4. Lưu ý vận hành
- **Env:** phải `source /network-volume/hungph-data/mri_venv/bin/activate` (python hệ thống thiếu torchio).
- **Detached:** phóng bằng `setsid ... &` để sống sót khi Claude/VS Code restart.
- **Resume:** mọi launcher bật `--resume` → bị kill chỉ mất ≤1 epoch (`last.pt`). Checkpoint = **trainable-only** (~10–40 MB).
- **2-best:** mỗi run xuất `best_acc.pt` + `best_kappa.pt`; `test_metrics.json` có `test`/`test_best_acc`/`test_best_kappa`.
- **Đĩa:** ~56 GB trống; checkpoint nhỏ nên toàn bộ ~44 run ≈ 2–3 GB. (Các run cũ `s1/s2/s3_none` còn full ~1.2 GB/cái.)
- **GPU:** MIG 3g.40gb — 2 luồng 3DINO (~13 GB/luồng) là trần an toàn; SM ~bão hoà ở 2 luồng.
- **Cập nhật kết quả:** sau mỗi run DONE → sửa [EVIKO_V4_LIVE_RESULTS.md](EVIKO_V4_LIVE_RESULTS.md) (bảng + nhận xét).

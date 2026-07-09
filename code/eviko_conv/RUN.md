# EViKO-Conv v4 — Spine chạy được (RUN)

Spine ráp: **frozen ViT-B inflate 2D→3D + 2 `DenseBranch` (pre/post) + head**, pipeline train/eval,
data **y hệt v3**. Lõi dense (`config/adapters/dense`) giữ nguyên; các file dưới là phần mới ráp quanh nó.

## File mới (spine)
| File | Vai trò |
|---|---|
| `backbone.py` | InflatedViT (timm-compatible) + `load_inflated_state` (inflate patch + interp pos) + registry `build_backbone` |
| `model.py` | `EvikoConvModel` (backbone+branches+head, freeze, identity-at-init) |
| `heads.py` | `SoftmaxHead`, `CornHead` + `corn_label_from_logits` |
| `losses.py` | `FocalLoss` (trên logits, KHÔNG double-softmax), `corn_loss`, `build_criterion` |
| `data.py` | `CustomDataset` + transforms torchio + `build_loaders` (trùng v3) |
| `run_config.py` | `RunConfig` (flag) + `default_adapter_cfg` |
| `engine.py` | `seed_everything`, `train`, `evaluate` + metric acc/QWK/MAE/off-by-one |
| `train.py` | CLI entrypoint |
| `../eviko_conv_train.ipynb` | notebook tương đương |

## Chạy (từ thư mục `code/`)
```bash
# smoke-test không cần weights/data thật? -> dùng notebook cell identity-at-init.
# train thật trên server (đường dẫn mặc định = v3):
python -m eviko_conv.train --backbone vit_base --head softmax --loss focal

# ablation (một biến mỗi lần):
python -m eviko_conv.train --dense_mode adjacent          # none|adjacent|full
python -m eviko_conv.train --dense_mix concat             # weighted_sum|concat
python -m eviko_conv.train --dp 32                        # 16|24|32
python -m eviko_conv.train --head corn --loss corn        # CORN ordinal
python -m eviko_conv.train --backbone vit_large --train_bs 24
```
Test lõi dense: `python -m eviko_conv.tests.test_dense`

## Giả định data (trùng v3, sửa trong `data.py`/`RunConfig` nếu khác)
- `.npz` key `data`, shape `(120,160,160)`; CSV cột `mri_path,kl_grade,subset`.
- `data_root=/network-volume/hieupt-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/`
- `csv=/network-volume/hieupt-data/data/unified_xray_mri_label.csv`
- `pretrained=/network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth`

## CHẠY NGAY được
- `vit_base/small/large` (cần file `.pth` timm; thiếu → random init vẫn chạy để smoke-test).
- `dense_mode/dense_mix/dp` (map thẳng `DenseAdapterCfg`), `conv multiscale` + reparameterize.
- `head softmax|corn`, `loss focal|ce|corn`, `pool cls|mean`.

## vit_3dino — GATED HuggingFace, đã wire sẵn (chạy được sau khi tải)

Loader **tự dò kiến trúc** từ checkpoint (dim/depth/heads/LayerScale/register token), resize patch-kernel +
pos-embed về lưới `10³`, strip prefix wrapper (`teacher.backbone.` …) và register/mask token. Không hardcode
kích thước → khớp dù 3DINO là ViT-S/B/L.

**Bước tải (làm 1 lần):**
1. Trình duyệt (tài khoản HF của bạn): mở https://huggingface.co/AICONSlab/3DINO-ViT → **Accept** license
   (CC-BY-NC-ND). Tạo token ở Settings → Access Tokens.
2. Trên server:
   ```bash
   pip install -U "huggingface_hub[cli]"
   export HF_TOKEN=hf_xxx
   huggingface-cli download AICONSlab/3DINO-ViT --local-dir weights/3dino --token $HF_TOKEN
   ls weights/3dino          # xem tên file .pth thật
   ```
3. Soi + chạy:
   ```bash
   # (tùy chọn) soi kiến trúc trước:
   python -c "from eviko_conv.backbone import inspect_3dino_ckpt as f; f('weights/3dino/<FILE>.pth')"
   # train:
   python -m eviko_conv.train --backbone vit_3dino \
          --pretrained_path weights/3dino/<FILE>.pth --head softmax --loss focal
   ```
   `build_eviko_model`/factory tự lấy `dim/depth` từ checkpoint → adapter khớp; `strict=False` +
   in missing/unexpected để bạn soi. **Lưu ý:** ta drop register token (bus chỉ mang 1000 patch);
   nếu missing/unexpected nhiều bất thường → chạy `inspect_3dino_ckpt` xem key có đúng convention DINOv2 không.

**License:** CC-BY-NC-ND + patent Sunnybrook → chỉ nghiên cứu; claim paper phải hedge. Đây là lý do giữ
chiến lược backbone-agnostic ≥3 backbone (vừa story vừa lá chắn pháp lý).

## ĐÃ THÊM (đợt test-plan, xem ../EVIKO_V4_TESTPLAN.md + run.sh)
- `--no_adapter` = **linear probe** (backbone frozen + head, bỏ DenseBranch) — baseline sàn encoder.
- AdamW khi `--weight_decay>0`; `--head_dropout`; expose `--pool/--seed/--lr/--max_lr/--dense_W_init/
  --early_stop_metric`. `train.py` ghi `meta.json`+`test_metrics.json`.
- `eviko_conv/viz.py` — confusion matrix, reliability/ECE, **W-heatmap (dense_W_pre/post.png)**, predictions.csv.
- `code/run.sh` — chạy tuần tự Stage 0-6 + viz + bảng tổng (skip-nếu-đã-xong).

## CHƯA (cần thêm code)
- `cls_path=identity`, `attn_pre/attn_post=none`, `cls_gating`, `use_vpt`: cần sửa `DenseConvAdapter`
  (hiện CLS luôn qua conv 1×1×1, pre=channel-attn/post=spatial-attn cố định). Để đợt sau.
- Gradient checkpointing cho ViT-L / 3DINO-L ở MIG 20GB: thêm `torch.utils.checkpoint` quanh block backbone.

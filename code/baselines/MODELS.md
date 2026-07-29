# MODELS — 16 baseline đã convert từ notebook

Mỗi folder = 1 notebook `code/*.ipynb`, dùng chung khung `common/`. Cột **params** = số tham số
TRAIN ĐƯỢC (đo bằng smoke-test CPU), đối chiếu bảng so sánh trong paper/slide.

| folder | notebook gốc | loại | pretrained | trainable params | đối chiếu |
|---|---|---|---|--:|---|
| densenet | densenet.ipynb | CNN 3D full-FT | — (scratch) | 11,247,749 | 11.24M ✓ |
| resnet18 | resnet18.ipynb | CNN 3D full-FT | — | 33,162,565 | 33.16M ✓ |
| mobilenetv2 | mobilenetv2.ipynb | CNN 3D full-FT | — | 2,358,725 | 2.35M ✓ |
| efficientnet | efficientnet.ipynb | CNN 3D full-FT | — | 4,694,785 | 4.69M ✓ |
| vit | vit.ipynb | ViT-B 3D full-FT | vit_base in21k | 88,161,797 | 88.16M ✓ |
| vpt | VPT.ipynb | PEFT (prompt) | vit_base in21k | 59,909 | 0.059M ✓ |
| adaptformer | adaptformer.ipynb | PEFT (adapter) | vit_base in21k | 1,211,909 | 1.21M ✓ |
| evp | evp1.ipynb | PEFT (FFT prompt) | vit_base in21k | 1,334,405 | 1,334,405 ✓ |
| ssf | ssf1.ipynb | PEFT (scale/shift) | vit_base in21k | 209,669 | 209,669 ✓ |
| dvpt | dvpt.ipynb | PEFT (deep prompt) | vit_base in21k | 458,753 | 458,753 ✓ |
| convpass | convpass.ipynb | PEFT (conv adapter) | vit_base in21k | 778,757 | 778,757 ✓ |
| lora | lora.ipynb | PEFT (LoRA q,v) | vit_base in21k | 151,301 | 151,301 ✓ |
| swin | Swin.ipynb | Swin 3D full-FT | SuPreM SwinUNETR | 8,065,847 | 8.06M ✓ |
| denseswin2 | DenseSwin2.ipynb | Swin + dense-adapter PEFT | SuPreM SwinUNETR | 174,701 | (biến thể nhóm) |
| densetransformer | densetransformer.ipynb | ViT + dense-adapter PEFT | vit_base in21k | 1,245,485 | ≈ Ours(New) 1.245M |
| eviko_v3 | EviKo_V3.ipynb | ViT + dense-adapter (concat) PEFT | vit_base in21k | 1,245,485 | Ours(Old) v3 |

## Ghi chú quan trọng (khác/đáng lưu ý so với notebook)
- **ssf1 ↔ ssf**: `ssf.ipynb` (636 dòng) là bản dở; folder `ssf` port từ **ssf1.ipynb** (bản đầy đủ SSF).
  `densetransformer-Copy2.ipynb` là bản trùng của `densetransformer.ipynb` → bỏ.
- **swin / denseswin2** dùng checkpoint **SuPreM SwinUNETR** (`supervised_suprem_swinunetr_2100.pth`),
  KHÔNG phải vit_base. `build_model` đọc path qua `--swin_pretrained` / `model_kwargs`, mặc định đúng path notebook.
- **eviko_v3 & densetransformer** cùng là dense-adapter v3 (ablation_id=11) → cùng 1.245M. Số này cao hơn
  "Ours (Old) 0.894M" trên slide vì slide dùng config gọn hơn; đã expose `--window/--conv_dim` để chỉnh xuống.
- **adaptformer**: `load_pretrain` của notebook gốc map sai index (do chèn Adapter làm lệch vị trí) nên
  attn/MLP in21k **không nạp** (chỉ nạp cls/conv_proj/pos/norm cuối). GIỮ NGUYÊN VĂN để tái lập đúng số paper.
  Nếu muốn nạp đủ, sửa key-map trong `adaptformer/src/model.py::load_pretrain`.
- **resnet18 / efficientnet / convpass**: có vài bug tiềm ẩn ở nhánh code chết trong notebook
  (zero_pads typo / same-padding ceil / eye(8)) — đã sửa để an toàn, không đổi đường chạy mặc định.
- Notebook gốc để `MODE` lung tung (diagnosis/detection); tất cả folder mặc định `--mode ordinal` (5 lớp KL) để
  khớp bảng paper. Đổi bằng `--mode`.

## Verify
`python -m <folder>.train --help` + build_model import: **16/16 PASS**. Mỗi model đã smoke-test forward CPU ra `(B,5)`.

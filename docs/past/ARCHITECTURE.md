# ARCHITECTURE.md — EViKO (v1 / v3 / v4)

> Tài liệu đọc-hiểu codebase. Bài toán chung: phân loại KL-grade (5 lớp) từ knee-MRI 3D,
> dựa trên frozen 3D-ViT (inflate từ ViT-2D ImageNet) + một lớp thích ứng nhẹ (PEFT).
> Mọi khẳng định về hành vi code đều kèm tham chiếu `file:dòng`.
> Data nằm trên cloud — phần data ở đây chỉ mô tả **interface**, không đụng tới nội dung.

## ⭐ Phả hệ phiên bản (đọc trước tiên)

Repo chứa **3 thế hệ EViKO**, cùng backbone ViT-B/16 inflation 2D→3D + frozen, khác nhau ở **lớp thích ứng**:

| Ver | Vị trí code | Lớp thích ứng | Trạng thái |
|---|---|---|---|
| **v1 = GAViKO** | `code/GAViKO/` (package) | VPT prompt + LLSA + CGPR (prompt gating) | Hoàn chỉnh, chạy được. Bản publish. |
| **v3** | `code/EviKo_V3.ipynb` (notebook) | **conv-bypass dense adapter** (concat-window) + strategies 2D→3D | Hoàn chỉnh, chạy được. |
| **v4** | `code/eviko_conv/` (package, **của bạn**) | **conv-bypass dense adapter** (learnable weighted-sum bus + multi-scale conv reparam) | **Mới xong phần lõi dense**, chưa ráp backbone/head. |

**Điểm mấu chốt:** v4 kế thừa thẳng **v3** (cùng ý tưởng dense conv-adapter), KHÔNG kế thừa v1/GAViKO.
Nhánh v1 (prompt + LLSA + CGPR) là hướng khác hẳn. Backbone ViT inflation là phần **chung cho cả 3**.

- Chi tiết từng cell của v3: xem [EVIKO_V3_NOTEBOOK.md](EVIKO_V3_NOTEBOOK.md).
- So sánh sâu v3 ↔ v4 + checklist port: mục **D** bên dưới.
- Chi tiết kiến trúc v1/GAViKO (backbone + PEFT): mục **B**, pipeline: mục **C**.

---

## A. Cây thư mục hoàn chỉnh (có chú thích)

```
EViKO/
├── ARCHITECTURE.md                     # (file này)
├── docs/                               # Tài liệu nghiên cứu (PDF/PPTX/XLSX) — không phải code
│   ├── EViKO.pdf, GAViKO_2_columns.pdf, GAViKO__Medical_Image_Analysis_Journal_.pdf
│   ├── 3D-DINO-ViT.pdf, SuPreM.pdf, Convpass.pdf   # tham khảo cho hướng SSL/pretrain
│   └── ...                             #  (revision checklist, thuyết minh đề tài)
│
├── code/
│   ├── GAViKO/                         # ★ EViKO v1 — PACKAGE HOÀN CHỈNH (prompt+LLSA+CGPR)
│   │   ├── README.md                   # HDSD: method, data format, quick start
│   │   ├── requirements.txt            # torch 2.7.1, torchio, timm(*), einops, wandb, thop...
│   │   ├── .gitignore
│   │   └── src/
│   │       ├── train.py                # ★ ENTRYPOINT — training loop (main() + argparse)
│   │       ├── eval.py                 # ★ ENTRYPOINT — eval trên split có nhãn (acc/kappa/AUC)
│   │       ├── inference.py            # ★ ENTRYPOINT — infer 1 thư mục .npz không nhãn
│   │       ├── configs/                # Config dạng YAML/JSON-flow (OmegaConf load)
│   │       │   ├── gaviko.yaml         #   config chính của GAViKO (backbone vit-l16, 32 prompts)
│   │       │   ├── vit.yaml            #   linear / full-fine-tune / bitfit baseline
│   │       │   ├── vpt.yaml            #   VPT (deep/shallow prompt)
│   │       │   ├── dvpt.yaml           #   Dynamic VPT
│   │       │   ├── adaptformer.yaml    #   Adaptformer adapter
│   │       │   ├── evp.yaml            #   Explicit Visual Prompting (FFT-guided)
│   │       │   ├── ssf.yaml            #   Scaling & Shifting Features
│   │       │   ├── melo.yaml           #   MeLO (LoRA-ViT)
│   │       │   └── deepspeed.yaml      #   template DeepSpeed (mặc định tắt)
│   │       ├── data/
│   │       │   └── dataset.py          # CustomDataset (+ CustomDatasetPrediction) — nạp .npz
│   │       ├── losses/
│   │       │   └── focal_loss.py       # FocalLoss (gamma) — adapt từ focal_loss_torch
│   │       ├── model/
│   │       │   ├── vision_transformer.py  # ★ BACKBONE 3D-ViT thuần (conv-patch + ViT blocks + head)
│   │       │   ├── gaviko.py           # ★ MÔ HÌNH GAViKO (VPT + LLSA + CGPR + AdaptiveFusionHead)
│   │       │   ├── vpt.py              #   PromptedVisionTransformer (deep/shallow VPT)
│   │       │   ├── dvpt.py             #   DynamicVisualPromptTuning
│   │       │   ├── adaptformer.py      #   Adaptformer (Adapter song song MLP)
│   │       │   ├── evp.py              #   ExplicitVisualPrompting (PromptGenerator + PatchEmbed)
│   │       │   ├── ssf.py              #   ScalingShiftingFeatures (LayerScale-style)
│   │       │   └── melo.py             #   MeLO — LoRA trên qkv của ViT (timm)
│   │       ├── utils/
│   │       │   ├── load_pretrained.py  # ★ Tải ViT timm + inflation 2D→3D + pos-interp + remap key
│   │       │   └── logging.py          # CSVLogger, setup_logging, MemoryUsageLogger, FLOPs util
│   │       └── asset/
│   │           └── image.png           # ảnh kiến trúc trong README
│   │
│   ├── eviko_conv/                     # ★ EViKO v4 (CỦA BẠN) — lõi dense conv-adapter, chưa ráp backbone/head
│   │   ├── __init__.py                 # export API (đợt "lõi dense"); ghi rõ CORN/CLS-gating/VPT/Backbone "đợt sau"
│   │   ├── config.py                   # DenseAdapterCfg (dataclass hyperparam): dp=16, dense_mode='full'...
│   │   ├── adapters.py                 # QuickGELU, CBAM-3D attn, MultiScaleConv3d (reparam k=7), DenseConvAdapter
│   │   ├── dense.py                    # DenseBus (ma trận W liên tầng học được + prune), DenseBranch
│   │   └── tests/
│   │       ├── test_dense.py           # unit test cho khối dense (đọc như spec)
│   │       └── __init__.py
│   │
│   ├── EviKo_V3.ipynb                  # ★ EViKO v3 — model hoàn chỉnh (UnifiedVisionTransformer + dense adapter)
│   │                                   #   → mô tả từng cell: EVIKO_V3_NOTEBOOK.md
│   ├── *.ipynb                         # Notebook thí nghiệm baseline (KHÔNG phải pipeline chính):
│   │   ├── VPT.ipynb, dvpt.ipynb, adaptformer.ipynb, ssf.ipynb, lora.ipynb, vit.ipynb, evp1.ipynb,
│   │   ├── convpass.ipynb, densetransformer.ipynb, DenseSwin2.ipynb, Swin.ipynb
│   │   └── resnet18/densenet/efficientnet/mobilenetv2.ipynb  # baseline CNN
│   └── .ipynb_checkpoints/             # rác autosave của Jupyter (bỏ qua)
│
├── EVIKO_V3_NOTEBOOK.md                # Mô tả chi tiết 34 cell của EviKo_V3.ipynb (v3)
```

**3 entrypoint** (đều có `if __name__ == "__main__"` + argparse `--config/--method/--results_dir`):
[train.py:530](code/GAViKO/src/train.py#L530), [eval.py:173](code/GAViKO/src/eval.py#L173),
[inference.py:159](code/GAViKO/src/inference.py#L159). Không có `console_scripts`/`pyproject`;
chạy trực tiếp `python src/train.py ...` từ gốc `GAViKO/` (để `src/` vào sys.path — README:193).

---

## B. Kiến trúc mô hình — EViKO v1 (GAViKO)

> Mục này mô tả **v1**. Backbone ViT inflation (B.1) là phần **dùng chung cho cả v3/v4**;
> phần VPT/LLSA/CGPR/head (B.2–B.6) là đặc thù riêng của v1.

Luồng lắp ráp: `Gaviko.__init__` → `mapping_vit(backbone)` lấy `(depth,heads,dim,mlp_dim)`
([load_pretrained.py:103](code/GAViKO/src/utils/load_pretrained.py#L103)) → dựng `conv_proj`,
`Transformer`, prompt params, head → nạp pretrained → `init_weights`.

### B.1 Backbone ViT-2D pretrained + inflation 2D→3D + positional interpolation

- **Patch-embed 3D bằng Conv3d** (thay linear patch của ViT gốc):
  [gaviko.py:383-385](code/GAViKO/src/model/gaviko.py#L383) — `nn.Conv3d(channels, dim, kernel=stride=(frame_patch_size, image_patch_size, image_patch_size))`.
  Với config: kernel/stride `(12,16,16)`, `channels=1`, `dim=1024` (vit-l16).
- **Số patch** `num_patches = (160/16)*(160/16)*(120/12) = 10*10*10 = 1000`
  [gaviko.py:369](code/GAViKO/src/model/gaviko.py#L369). Khớp `DHW=(10,10,10)` trong config.
- **Tải backbone qua timm**: `vit-{t,s,b,l}16 → vit_*_patch16_224_in21k`, `pretrained=True`, cache `./pretrained/`
  [load_pretrained.py:14-28](code/GAViKO/src/utils/load_pretrained.py#L14).
- **Mean-kernel inflation 2D→3D**: [load_pretrained.py:46-51](code/GAViKO/src/utils/load_pretrained.py#L46).
  Lấy `patch_embed.proj.weight` `[768,3,16,16]` → mean theo channel (3→1) → `unsqueeze` chiều depth →
  `repeat(depth)` với `depth = frame_patch_size` (=12). Kết quả `[dim,1,12,16,16]` khớp Conv3d.
- **Positional interpolation 2D→3D**: [load_pretrained.py:34-44](code/GAViKO/src/utils/load_pretrained.py#L34).
  Tách `cls` khỏi `pos_embed` `[1,196,768]`, reshape `14×14` → `trilinear` interpolate lên
  `new_size³ = round(1000^(1/3)) = 10³` → nối lại cls. **Lưu ý:** giả định lưới pretrain là vuông
  `14×14` (hard-code `int(196**0.5)`).
- **Remap tên trọng số** timm→code: `blocks.*` tách thành `transformer.attns.*` và `transformer.mlps.*`;
  `attn.qkv→to_qkv`, `attn.proj→to_out.0`, `mlp.fc1→net.1`, `mlp.fc2→net.4`, `norm1→...attns.norm`, `norm2→...mlps.net.0`
  ([load_pretrained.py:54-98](code/GAViKO/src/utils/load_pretrained.py#L54)). Nạp `strict=False`
  ([gaviko.py:440](code/GAViKO/src/model/gaviko.py#L440)) → các module PEFT (prompt/LLSA/head) giữ random init.
- **Khối Transformer chuẩn** (Attention + FeedForward, pre-LN, residual) dùng lại từ
  [vision_transformer.py:26-89](code/GAViKO/src/model/vision_transformer.py#L26): GAViKO import
  `vision_transformer.Attention/FeedForward` ([gaviko.py:281-289](code/GAViKO/src/model/gaviko.py#L281)).

### B.2 VPT — learnable prompt tokens

- **Định nghĩa**: `prompt_embeddings` và `prompt_positional_embedding`, cùng shape `[1, num_prompts, dim]`
  [gaviko.py:422-423](code/GAViKO/src/model/gaviko.py#L422). Mặc định hàm `num_prompts=8`
  ([gaviko.py:344](code/GAViKO/src/model/gaviko.py#L344)) nhưng **config dùng `num_prompts=32`**
  ([gaviko.yaml:32](code/GAViKO/src/configs/gaviko.yaml#L32)).
- **Prepend**: trong `forward`, thứ tự token là **[prompts | CLS | image]**
  ([gaviko.py:536-540](code/GAViKO/src/model/gaviko.py#L536)): nối `cls+image` trước, rồi prepend
  `prompt_embeddings.expand(B,...)` lên đầu → `[B, num_prompts+1+N, dim]`. Cộng positional bằng
  `cat([prompt_positional_embedding, pos_embedding])` [gaviko.py:541-543](code/GAViKO/src/model/gaviko.py#L541).
- Đây là **deep/shared prompt refresh**: prompt được "làm tươi" ở **mỗi block** bởi module CGPR (xem B.4),
  không phải chỉ prepend một lần.

### B.3 LLSA — Lightweight Local Self-Attention

- **Lớp `LocalSelfAttention`** [gaviko.py:189-244](code/GAViKO/src/model/gaviko.py#L189).
  - Bottleneck: `proj_down: dim→local_dim` (mặc định `local_dim=20`), QKV trên latent 20-chiều,
    `proj_up: local_dim→dim` ([gaviko.py:204-207](code/GAViKO/src/model/gaviko.py#L204)) → "lightweight".
  - **Window size** `local_k` (config `[6,6,6]`, mặc định `(3,6,6)`) trên lưới `DHW=(10,10,10)`.
  - **Local mask** dựng sẵn: với mỗi token `(d,h,w)`, chỉ cho attend trong cửa sổ `dk×hk×wk`;
    ngoài cửa sổ set `-inf` ([gaviko.py:212-227](code/GAViKO/src/model/gaviko.py#L212)), cộng vào
    logits attention [gaviko.py:235-237](code/GAViKO/src/model/gaviko.py#L235). Mask chỉ áp trên
    `N=1000` image token (local path **chỉ nhận image tokens**, không có prompt/CLS).
- **Cách cắm vào block**: trong `Transformer.forward`, `local_features` (chỉ image tokens) đi qua
  `local_attns[shared_idx]` với residual, song song với nhánh global
  ([gaviko.py:298-304](code/GAViKO/src/model/gaviko.py#L298)). Kết quả local được CGPR dùng làm "local context".
- **Chia sẻ tham số**: `share_factor` (config `=1`) → `num_unique = ceil(depth/share_factor)` module LLSA
  ([gaviko.py:269-274](code/GAViKO/src/model/gaviko.py#L269)); `share_factor=1` nghĩa mỗi block một LLSA riêng.

### B.4 CGPR — Context-Gated Prompt Refiner (trong code là `Awakening_Prompt`, GPA)

Lớp `Awakening_Prompt` [gaviko.py:121-187](code/GAViKO/src/model/gaviko.py#L121). Refine prompt mỗi block:

1. Chiếu global tokens & local tokens xuống latent (`proj_down: dim→prompt_latent_dim=20`) [gaviko.py:155-156].
2. Tách `prompts / cls / global_img` [gaviko.py:159-161](code/GAViKO/src/model/gaviko.py#L159).
3. **Gating dẫn bởi CLS token** — hai đầu điều khiển đều lấy input là `cls_latent`:
   - `PromptRelevantEstimator` (`cls_analyzer`, [gaviko.py:20-47](code/GAViKO/src/model/gaviko.py#L20)):
     `LN→Linear(→64)→GELU→Linear(→num_prompts)→Sigmoid` → **prompt_importance** `[B,1,num_prompts]`
     ([gaviko.py:164](code/GAViKO/src/model/gaviko.py#L164)).
   - `PromptContextFusion` (`gl_balancer`, [gaviko.py:48-70](code/GAViKO/src/model/gaviko.py#L48)):
     `LN→Linear(→1)→Sigmoid` → **global_weight** `[B,1,1]` ([gaviko.py:167](code/GAViKO/src/model/gaviko.py#L167)).
4. **Global path**: cross-attn prompt→image tokens (`GlobalAttention`, [gaviko.py:97-107]);
   **Local path**: cross-attn prompt→local context (`LocalAttention`, [gaviko.py:110-119]).
5. **Fusion động**: `fused = global_weight·global_ctx + (1-global_weight)·local_ctx`
   [gaviko.py:175](code/GAViKO/src/model/gaviko.py#L175); nhân prompt_importance → `enhanced_prompts`
   [gaviko.py:178](code/GAViKO/src/model/gaviko.py#L178); ghép lại `[prompts|cls|img]` và `proj_up`
   [gaviko.py:181-187](code/GAViKO/src/model/gaviko.py#L181).
6. **Cắm vào block**: `global_tokens = mlp(global_tokens) + global_tokens + prompt_refine`
   ([gaviko.py:304](code/GAViKO/src/model/gaviko.py#L304)) — refine cộng vào residual sau MLP mỗi layer.

Thứ tự 1 block ([gaviko.py:298-304](code/GAViKO/src/model/gaviko.py#L298)):
`local_attn(local)+res → attn(global)+res → CGPR(global,local) → mlp(global)+global+CGPR`.

### B.5 Phần đóng băng / trainable

Điều khiển bởi `freeze_vit` (config `True`) [gaviko.py:428-434](code/GAViKO/src/model/gaviko.py#L428):
- **FROZEN** (`requires_grad=False`): key chứa `transformer` (gồm `attns`, `mlps`, `norm`),
  `cls_token`, `conv_proj`, `pos_embedding`. → toàn bộ backbone ViT bị đóng băng.
- **TRAINABLE** (`requires_grad=True`): key chứa `head`, `prompt` (`prompt_embeddings`,
  `prompt_positional_embedding`, các `prompt_projs`=CGPR), `local_attn` (các LLSA).
- Ngoài ra `train()` được override để giữ backbone ở `eval()` (tắt dropout backbone) khi `freeze_vit`,
  chỉ để LLSA/CGPR/head ở train mode [gaviko.py:513-528](code/GAViKO/src/model/gaviko.py#L513).
- Các method khác chọn tham số học theo tên trong `train.py`: `linear` chỉ `head`
  [train.py:114-121], `bitfit` chỉ `bias`+`head` [train.py:129-137].

### B.6 Head phân loại & pooling

- **`AdaptiveFusionHead`** [gaviko.py:308-325](code/GAViKO/src/model/gaviko.py#L308): một `nn.Linear(dim, num_classes)`.
- **Pooling mặc định = "Prompt-CLS Pool"**: `head( x[:, 0:num_prompts+1].mean(dim=1) )`
  [gaviko.py:316](code/GAViKO/src/model/gaviko.py#L316) — trung bình các prompt token + CLS token.
  Các chiến lược khác (CLS-only, Prompt-only, Image-only, Prompt-Image) bị comment sẵn [gaviko.py:317-324].
- **`num_classes=5`** ([gaviko.yaml:27](code/GAViKO/src/configs/gaviko.yaml#L27)) → **softmax 5 lớp**, KHÔNG phải ordinal/CORN.
  Loss là CrossEntropy hoặc Focal (xem C.2), argmax để dự đoán ([train.py:328](code/GAViKO/src/train.py#L328)).
  → *Ghi chú:* dù bài toán KL-grade có bản chất thứ tự, code hiện coi là phân loại danh mục (nominal).

---

## C. Pipeline & hạ tầng — EViKO v1 (GAViKO)

> Pipeline của **v1** (script `train.py/eval.py/inference.py`). Pipeline của v3 nằm trong notebook
> (xem [EVIKO_V3_NOTEBOOK.md](EVIKO_V3_NOTEBOOK.md) cell 16–33); v4 chưa có pipeline train.
> Khác biệt then chốt v3 so với v1: **có seed đầy đủ, augmentation intensity bật thật, 3 chế độ nhãn
> (ordinal/diagnosis/detection), eval phong phú hơn (MAE/off-by-one/ECE/ROC), lưu full-checkpoint resume được.**

### C.1 Data interface (KHÔNG đụng data, chỉ interface)

- **Định dạng đầu vào**: file `.npz`, key `'data'`, mảng shape `(frames, H, W)` ví dụ `(120,160,160)`
  ([README:95](code/GAViKO/README.md#L95), [dataset.py:16-19](code/GAViKO/src/data/dataset.py#L16)).
  Dataset `np.expand_dims(...,0)` → `(1, D, H, W)` rồi transform → tensor.
- **Nhãn**: cột `kl_grade` (int) [dataset.py:23](code/GAViKO/src/data/dataset.py#L23).
- **CSV mô tả split**: cột bắt buộc `mri_path`, `kl_grade`, `subset∈{train,val,test}`
  ([train.py:65-69](code/GAViKO/src/train.py#L65)). `image_folder` (nếu set) được join với `mri_path`
  ([dataset.py:11-14](code/GAViKO/src/data/dataset.py#L11)).
- **Đường dẫn trỏ data cloud** — hard-code trong config (cần chỉnh khi chạy):
  `data.data_path`, `data.image_folder`, `data.test_data`
  ([gaviko.yaml:9-11](code/GAViKO/src/configs/gaviko.yaml#L9)) — hiện trỏ `/mnt/e/workspace/gsoft/...`.
- **Dataset/DataLoader**: `CustomDataset` (train/val/test có nhãn), `CustomDatasetPrediction` (infer không nhãn,
  [dataset.py:30-49](code/GAViKO/src/data/dataset.py#L30)); DataLoader `batch_size`(=4), `num_workers`(=8),
  `pin_memory=True`, shuffle chỉ ở train ([train.py:75-77](code/GAViKO/src/train.py#L75)).
- **Augmentation/transform 3D (torchio)** [train.py:38-62](code/GAViKO/src/train.py#L38):
  - train: `RandomAffine(degrees=15,p=.5)` + `RandomFlip(axes=0)` (spatial, p=1) → `RescaleIntensity(0,1)`.
  - **Nhóm intensity augment (Noise/BiasField/Blur/Motion) được ĐỊNH NGHĨA nhưng COMMENT** (không dùng) [train.py:43-52].
  - val/test/inference: chỉ `RescaleIntensity(0,1)` [train.py:56-62], [inference.py:29-31].

### C.2 Training loop

[train.py:80-504](code/GAViKO/src/train.py#L80). Vòng chuẩn PyTorch (không dùng Lightning/HF Trainer):
- **Loss**: `focal_loss` → `FocalLoss(gamma=1.2)` [train.py:176-177]; else `CrossEntropyLoss` [train.py:179].
  FocalLoss tự softmax bên trong ([focal_loss.py:84-91](code/GAViKO/src/losses/focal_loss.py#L84)).
- **Optimizer**: `Adam(trainable_params, lr=1e-4, eps=1e-4 nếu fp16 else 1e-8)` [train.py:185-189].
  Chỉ truyền tham số `requires_grad=True`.
- **Scheduler**: `OneCycleLR(max_lr=3e-4, pct_start=.3, div_factor=10, final_div_factor=1000, anneal='cos', three_phase=False)`
  [train.py:197-206], `total_steps = steps_per_epoch * num_epochs`, `scheduler.step()` mỗi batch [train.py:319].
- **Grad clip**: `clip_grad_norm_(max_norm=1.0)` [train.py:315-316].
- **Mixed precision**: **KHÔNG dùng autocast**. Thay vào đó cast cả model & input sang `float16` thủ công
  khi `train.fp16=True` ([train.py:157](code/GAViKO/src/train.py#L157), [train.py:298]).
  `GradScaler` được tạo [train.py:254] **nhưng không được sử dụng** trong nhánh non-deepspeed (gọi `loss.backward()` trực tiếp) → xem E.
- **Grad accumulation**: config có `accumulation_steps=1` nhưng **không có logic tích luỹ** trong loop (bước mỗi batch).
- **Seed**: **không set seed ở bất kỳ đâu** → không tái lập được → xem E.
- **Early stopping**: `patience=15` epoch theo `val_acc` [train.py:487-492].
- **DeepSpeed**: nhánh song song (tắt mặc định) [train.py:232-243], [train.py:268-292].

### C.3 Config system

- **OmegaConf** load file `.yaml` (thực chất YAML/JSON-flow mapping) [train.py:518], override method/results_dir
  bằng **argparse** [train.py:507-524]. Không dùng Hydra.
- `--method deep_vpt/shallow_vpt` set `deep_prompt=True/False` [train.py:520-523].
- **Siêu tham số then chốt (gaviko.yaml)**: backbone `vit-l16` (dim 1024, depth 24), `image_size 160`,
  `image_patch_size 16`, `frames 120`, `frame_patch_size 12`, `num_classes 5`, `num_prompts 32`,
  `prompt_latent_dim 20`, `local_dim 20`, `local_k [6,6,6]`, `DHW [10,10,10]`, `share_factor 1`,
  `freeze_vit True`, `fp16 True`, `attn_drop/proj_drop 0.2`, `dropout/emb_dropout 0.1`;
  train: `num_epochs 30`, `lr 1e-4`, `loss focal_loss`, `patience 15`, `save_threshold 0.0`
  ([gaviko.yaml:13-66](code/GAViKO/src/configs/gaviko.yaml#L13)).
  *Lưu ý:* các key `depth/heads/dim/mlp_dim` trong yaml **bị bỏ qua** — code luôn lấy từ `mapping_vit(backbone)`.

### C.4 Checkpoint & logging

- **Lưu checkpoint**: khi `val_acc` cải thiện & `> save_threshold`, lưu **chỉ tham số trainable** (lọc theo
  `tuning_params`) [train.py:472-483] vào
  `{save_dir}/experiments/{method}/{method}_{backbone}_best_model_epoch{E}_acc{ACC}.pt` [train.py:466-469].
- **Nạp checkpoint (eval/infer)**: `load_vanilla_pretrain_with_adapters` = merge trọng số ViT gốc (timm) với
  checkpoint PEFT [load_pretrained.py:150-156](code/GAViKO/src/utils/load_pretrained.py#L150), nạp `strict=False`
  ([eval.py:91-92](code/GAViKO/src/eval.py#L91)).
- **Logging**: `CSVLogger` ghi metric per-step/epoch (file versioned) [logging.py:9-54]; `setup_logging`
  ghi `.log` [logging.py:56-75]; `MemoryUsageLogger` in RAM/VRAM (colorama) [logging.py:146+];
  FLOPs qua `torchprofile.profile_macs` + `analyze_model_computation` [train.py:246-252].
- **wandb**: tuỳ chọn, mặc định `enable=False` [gaviko.yaml:67-74], khởi tạo & log ở train.py:90-98/354-459.
  Không dùng tensorboard.

### C.5 Eval

[eval.py:22-153](code/GAViKO/src/eval.py#L22) — chạy trên `subset=='val'`:
- **Metrics**: `accuracy_score`, `cohen_kappa_score(weights='quadratic')` (QWK), `roc_auc_score(multi_class='ovr', average='macro')`
  [eval.py:120-122](code/GAViKO/src/eval.py#L120). Xuất CSV dự đoán + file `*_metrics.txt`.
- **Không có linear-probe riêng** như một script; "linear" là một `--method` (head trên frozen ViT) trong train.
- `inference.py` chỉ xuất `argmax` cho mọi `.npz` trong `image_folder`, không tính metric.

---

## D. Phả hệ chi tiết — so sánh EViKO v3 ↔ v4 + checklist port

**Cùng dòng ý tưởng:** conv-bypass dense adapter đặt song song attention (pre) và FFN (post) trong mỗi
block ViT frozen; adapter down-project → reshape 3D → conv/attn → up-project (zero-init) → cộng residual;
các adapter nối liên tầng (dense). v4 = refactor + nâng cấp v3.

### D.1 Bảng khác biệt (lớp adapter)

| Khía cạnh | v3 (`UnifiedDenseAdapter`, `EviKo_V3.ipynb` cell 12) | v4 (`DenseConvAdapter`, [adapters.py:127](code/eviko_conv/adapters.py#L127)) |
|---|---|---|
| **Cơ chế liên tầng** | **Concat-window**: ghép `window` bottleneck trước vào input, `input_dim = D + window·conv_dim` (`window=12`) | **Weighted-sum học được**: `DenseBus` ma trận `W (L,L)` softmax + tril-mask + **prune** ([dense.py:17-72](code/eviko_conv/dense.py#L17)); concat còn là nhánh ablation |
| **Conv** | 1 `Conv3d` k=3, mode cấu hình (conv/channel/spatial/cbam, 9 mode) | `MultiScaleConv3d` 3 nhánh dilated {1,2,3} **gập thành 1 conv k=7 khi infer** ([adapters.py:69-121](code/eviko_conv/adapters.py#L69)) |
| **Down-proj** | **2 tầng**: `down(D→2·conv_dim) → reduce_to_conv(→conv_dim)` | **1 tầng** gộp `Linear(dim→dp)` ([adapters.py:149](code/eviko_conv/adapters.py#L149)) |
| **CLS token** | đưa **qua** adapter (reshape `1×1×1`) | **tách riêng**: CLS đi thẳng residual, bus chỉ mang 1000 patch ([adapters.py:188-202](code/eviko_conv/adapters.py#L188)) |
| **pre/post adapter** | mode cấu hình tự do, đối xứng | **cố định**: pre=conv+channel-attn, post=conv+spatial-attn ([adapters.py:152-155](code/eviko_conv/adapters.py#L152)) |
| **State liên tầng** | list `prev_pre/prev_post` truyền trong forward | `history` reset mỗi forward, reentrant-safe ([dense.py:75-141](code/eviko_conv/dense.py#L75)) |
| **Runner block** | `UnifiedDenseTransformer` (cell 12f) | `DenseBranch` (1 trục pre/post) |
| **Diễn giải** | không | `get_weight_matrix()` (heatmap W) + `apply_sparsify()` |

**v4 gọn/tốt hơn:** dense có trọng số học được + diễn giải + prune được; conv đa tỉ lệ gập được → infer rẻ;
bỏ tầng down trung gian thừa; CLS không bị conv làm nhiễu.

### D.2 v4 còn THIẾU gì so với v3 (checklist port — v4 mới có phần lõi adapter)

v4 docstring tự ghi ([__init__.py:8](code/eviko_conv/__init__.py#L8)): *"CORN / CLS-gating / VPT / BackboneAdapter đợt sau"*.
Cụ thể v3 **có** mà v4 **chưa**:

1. **Backbone tích hợp** — v3 có `UnifiedVisionTransformer` (conv_proj + pos-embed + freeze + `load_pretrain` remap timm-`.pth`) (cell 12g). v4 chỉ có adapter rời, chưa có class model bọc quanh.
2. **Chiến lược 2D→3D** — v3 có `DepthPositionAdapter`, `PatchEmbedAdapter`, `Visual3DPrompt` + `smart_kernel_inflation` (Gaussian center-weighted) (cell 12c). v4 chưa có.
3. **Head + loss** — v3 dùng `mlp_head` Linear softmax 5 lớp + `FocalLoss(gamma=1.2)`. **Cả v3 lẫn v4 hiện CHƯA có CORN** — CORN là thứ v4 dự định thêm.
4. **Vòng train + eval ordinal** — v3 có `train`/`validate`/`evaluate_model` + QWK/MAE/off-by-one/ECE/ROC (cell 25/26/32). v4 chưa có pipeline.

→ Để chạy được v4 end-to-end, cần port (1)(3)(4) từ v3 sang, ráp `DenseBranch` vào chỗ `UnifiedDenseTransformer`.
Bảng ánh xạ cell↔khối chi tiết: xem [EVIKO_V3_NOTEBOOK.md](EVIKO_V3_NOTEBOOK.md) mục "ánh xạ cell → khối v4".

---

## E. Bản đồ tái sử dụng cho dự án pretrain mới (SSL 3D-ViT: Vol-JEPA + SIGReg)

Mục tiêu dự án kế: pretrain một **3D-ViT đẳng hướng ĐỘC LẬP** (encoder), tách khỏi PEFT/head của GAViKO.
Ranh giới cốt lõi: **"backbone thuần"** = `VisionTransformer` + `load_pretrained` (conv-patch 3D, ViT blocks,
pos-embed); **"phần PEFT bọc quanh"** = tất cả trong `gaviko.py` (prompt, LLSA, CGPR, AdaptiveFusionHead).

### ✅ REUSE trực tiếp
| Thành phần | file:dòng | Ghi chú |
|---|---|---|
| Conv3d patch-embed (patchify 3D) | [vision_transformer.py:126-128](code/GAViKO/src/model/vision_transformer.py#L126) / [gaviko.py:383-385](code/GAViKO/src/model/gaviko.py#L383) | Chính là patch-embed encoder cần cho JEPA |
| Khối `Attention` / `FeedForward` / `Transformer` chuẩn | [vision_transformer.py:26-89](code/GAViKO/src/model/vision_transformer.py#L26) | ViT block đẳng hướng, pre-LN, dùng lại nguyên |
| Mean-kernel inflation 2D→3D | [load_pretrained.py:46-51](code/GAViKO/src/utils/load_pretrained.py#L46) | Khởi tạo encoder từ ImageNet ViT |
| Positional interpolation 2D→3D (trilinear) | [load_pretrained.py:34-44](code/GAViKO/src/utils/load_pretrained.py#L34) | Cần cho pos-embed 3D |
| `mapping_vit` (cấu hình t/s/b/l) | [load_pretrained.py:103-120](code/GAViKO/src/utils/load_pretrained.py#L103) | Tiện chọn size encoder |
| Dataset/DataLoader nạp `.npz` | [dataset.py:1-49](code/GAViKO/src/data/dataset.py#L1) | Data loading tái dùng (bỏ nhãn cho SSL) |
| Transform 3D torchio | [train.py:38-62](code/GAViKO/src/train.py#L38) | Augmentation cho views JEPA (bật lại nhóm intensity) |
| CSVLogger / setup_logging / FLOPs util | [logging.py](code/GAViKO/src/utils/logging.py) | Hạ tầng log dùng chung |

### 🔧 REUSE có sửa
| Thành phần | file:dòng | Sửa gì |
|---|---|---|
| `VisionTransformer` như **encoder** | [vision_transformer.py:91-164](code/GAViKO/src/model/vision_transformer.py#L91) | Bỏ `mlp_head`/`to_latent`; trả về token embeddings (không pool) để JEPA predict-in-latent; tách hàm `forward_features` |
| Remap-key loader (`load_pretrain`) | [load_pretrained.py:8-99](code/GAViKO/src/utils/load_pretrained.py#L8) | Ánh xạ key đang gắn với cấu trúc `transformer.attns/mlps` của repo này — cần chỉnh khi encoder mới đổi tên module |
| `conv_proj`/pos-embed init | [gaviko.py:383-388](code/GAViKO/src/model/gaviko.py#L383) | Với JEPA cần masking/positional cho target & context encoder; tái dùng nhưng thêm cơ chế mask token |
| Training loop | [train.py:80-504](code/GAViKO/src/train.py#L80) | Thay loss phân loại bằng JEPA (predict-in-latent) + SIGReg anti-collapse; thêm EMA target encoder, seed, autocast thật |

### ❌ KHÔNG dùng cho pretrain (thuần downstream/PEFT)
| Thành phần | file:dòng | Lý do |
|---|---|---|
| `Awakening_Prompt` (CGPR) + `PromptRelevantEstimator` + `PromptContextFusion` | [gaviko.py:20-187](code/GAViKO/src/model/gaviko.py#L20) | Prompt refiner gated bởi CLS — cơ chế PEFT downstream |
| `LocalSelfAttention` (LLSA) | [gaviko.py:189-244](code/GAViKO/src/model/gaviko.py#L189) | Module adapter local, không thuộc encoder đẳng hướng |
| VPT prompt params + prepend | [gaviko.py:422-423](code/GAViKO/src/model/gaviko.py#L422), [gaviko.py:536-543](code/GAViKO/src/model/gaviko.py#L536) | Prompt tuning — downstream |
| `AdaptiveFusionHead` (Prompt-CLS pool + Linear 5 lớp) | [gaviko.py:308-325](code/GAViKO/src/model/gaviko.py#L308) | Head phân loại KL — không dùng khi SSL |
| Focal loss / CrossEntropy | [focal_loss.py](code/GAViKO/src/losses/focal_loss.py), [train.py:176-179](code/GAViKO/src/train.py#L176) | Loss có nhãn — thay bằng JEPA+SIGReg |
| Các method PEFT khác (`vpt/dvpt/adaptformer/evp/ssf/melo`) | `code/GAViKO/src/model/*.py` | Baseline PEFT downstream, không liên quan pretrain |
| `code/eviko_conv/*` (v4) + dense adapter của v3 | [code/eviko_conv/](code/eviko_conv/) | Lớp thích ứng downstream (conv dense adapter) — không phải encoder SSL |

**Ranh giới rõ:** để có "backbone đẳng hướng" tự pretrain, chỉ cần
`VisionTransformer.conv_proj + pos_embedding + cls_token + transformer(Attention/FeedForward)` cộng bộ
`load_pretrained` (inflation + pos-interp). Mọi thứ trong `Gaviko` **ngoài** 4 thành phần đó là lớp bọc PEFT.

---

## F. Điểm mơ hồ / rủi ro (EViKO v1/GAViKO)

1. **`GradScaler` tạo nhưng không dùng** ([train.py:254](code/GAViKO/src/train.py#L254)): nhánh non-deepspeed
   gọi `loss.backward()`/`optimizer.step()` trực tiếp trên model đã `.half()`. FP16 thủ công không có
   loss-scaling/autocast → rủi ro overflow/underflow, unstable. (README:195 khuyên tắt fp16 nếu lỗi.)
2. **Không set seed** ở bất kỳ đâu (train/eval/inference) → kết quả không tái lập.
3. **`accumulation_steps` khai báo nhưng không có logic grad-accum** trong loop.
4. **Bug init nhiều khả năng copy-paste**: [gaviko.py:503](code/GAViKO/src/model/gaviko.py#L503)
   `nn.init.zeros_(local_attn.proj_down.bias)` — lặp lại `proj_down.bias` thay vì `proj_up.bias`
   (dòng 494 đã zero `proj_down.bias`); `proj_up.bias` không được zero-init như ý định.
5. **Metric epoch bị chia sai mẫu số**: `train_loss = running_loss / len(train_loader)` nhưng `running_loss`
   cộng `loss*batch_size` [train.py:327,365] → thang loss/epoch không nhất quán (per-step lại chia `len(ds)*(epoch+1)`
   [train.py:329-330], tích luỹ theo epoch một cách khác thường). Không ảnh hưởng train nhưng log gây hiểu nhầm.
6. **`current_lr` luôn fallback `3e-4`** trong CSV log: `model.get_lr()`/`engine.get_lr()` không tồn tại
   ([train.py:321,404](code/GAViKO/src/train.py#L321)) → cột `lr` trong CSV không phản ánh OneCycleLR thật
   (chỉ wandb log đúng `optimizer.param_groups[0]['lr']`).
7. **Đường dẫn hard-code** trong config trỏ máy khác: `/mnt/e/workspace/gsoft/...`
   ([gaviko.yaml:9-11,62](code/GAViKO/src/configs/gaviko.yaml#L9)); default `--config` trong code trỏ file
   không tồn tại (`configs/original_gaviko.yaml` [train.py:509], `/workspace/.../original_gaviko.yaml`
   [inference.py:163]) → phải luôn truyền `--config` đúng.
8. **`eval.py` tính AUC trên tập `val`** (không phải `test`) [eval.py:35]; `roc_auc_score` yêu cầu đủ mặt
   của cả 5 lớp trong batch/tập — dễ lỗi nếu split thiếu lớp.
9. **Positional interp giả định lưới pretrain vuông** `int(196**0.5)=14` [load_pretrained.py:37] — sẽ sai nếu
   backbone có số patch khác 196.
10. **Comment lệch code trong LLSA**: [gaviko.py:230](code/GAViKO/src/model/gaviko.py#L230) ghi
    `N = num_prompt + image_tokens` nhưng thực tế local path chỉ nhận image tokens (mask dựng cho N=1000).
11. **`num_prompts` mặc định hàm (8) ≠ config (32)**; `DHW` mặc định `(10,10,10)` phải khớp thủ công với
    `image/patch/frame size` — không có assert liên kết `DHW == num_patches^(1/3)`.
12. **`Gaviko` không nhận `fp16` an toàn với deepspeed**: nhánh deepspeed `model.half()` [train.py:159] rồi
    `del model` [train.py:239] — luồng ít được test (README nói DeepSpeed "wired but disabled").
13. **`eviko_conv/` (v4)** mới có **phần lõi dense adapter**, **chưa nối** backbone/head/train — cần port
    từ v3 (xem mục D.2). Docstring ghi "CORN/CLS-gating/VPT/BackboneAdapter đợt sau"
    ([eviko_conv/__init__.py:8](code/eviko_conv/__init__.py#L8)).

### Rủi ro riêng của EViKO v3 (`EviKo_V3.ipynb`)
Xem chi tiết trong [EVIKO_V3_NOTEBOOK.md](EVIKO_V3_NOTEBOOK.md) mục cuối. Tóm tắt:
- `criterion(Softmax(logits), labels)` (cell 25/32) — cần chắc `FocalLoss` package kỳ vọng prob, tránh double-softmax.
- `NUM_CLASSES` cứng =5, không đổi theo `MODE` (diagnosis=3/detection=2 sẽ lệch head).
- Module 2D→3D (decomposed pos / patch adapter / visual prompt) **định nghĩa nhưng không bật** ở config mặc định (cell 13).
- Đường dẫn hard-code `/network-volume/hieupt-data/...`.

*(Ghi chú CORN: head của **cả v1 lẫn v3** là **softmax 5 lớp** (CrossEntropy/Focal), **không phải CORN/ordinal-regression**
dù v3 xử lý bài toán ordinal. Chuỗi "CORN" chỉ xuất hiện như kế hoạch tương lai trong docstring `eviko_conv` (v4).)*

# EViKO v3 — Mô tả chi tiết từng cell (`code/EviKo_V3.ipynb`)

> Notebook v3 là **model conv-bypass dense adapter** trên frozen ViT-B/16 cho phân loại KL-grade knee-MRI.
> Đây là bản tiền thân trực tiếp của v4 (`code/eviko_conv/`). Toàn bộ code nằm trong 1 notebook monolithic:
> **25 code cell + 9 markdown cell = 34 cell**. Đánh số cell theo đúng index trong `.ipynb`.
>
> Quy ước: mọi shape giả định config mặc định — ViT-B/16, `dim=768`, `depth=12`, ảnh `160×160×120`,
> patch `16×16×12` → lưới patch `(D,H,W)=(10,10,10)` = **1000 patch token** (+1 CLS = 1001 token).

---

## Tổng quan luồng notebook

```
Import (1) → Device (2) → Seed (4) → Dataset/Loader (6-9)
   → [CELL 12: TOÀN BỘ ĐỊNH NGHĨA MODEL]  ← trái tim notebook
   → create_model (13) → khởi tạo model (14)
   → Loss (16) → Optimizer+Scheduler (18)
   → Setup log/state (20-21) → Checkpoint utils (23) → Metric/plot utils (24)
   → train_one_epoch/validate (25) → train() main loop (26)
   → CHẠY TRAIN (30)
   → Evaluation utils (32) → load best + full eval trên test (33)
```

---

## MD CELL 0 — "# Import Libs"
Tiêu đề mục import.

## CODE CELL 1 — Import thư viện
Import `torch`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`, `PIL`, `torchio as tio`,
`einops` (`rearrange/repeat/Rearrange`), `pywt` (PyWavelets — import nhưng **không dùng** trong luồng chính),
và cụm metric của sklearn (`confusion_matrix`, `classification_report`, `cohen_kappa_score`,
`accuracy_score`, `precision_recall_fscore_support`, `roc_auc_score`, `roc_curve`).
Tắt warning của torchio. **Ghi chú:** `timm`/`torchvision` bị comment → v3 **không** tải backbone qua timm mà
nạp từ file `.pth` local (xem cell 12 `load_pretrain`).

## CODE CELL 2 — Chọn device
`device = 'cuda' if torch.cuda.is_available() else 'cpu'`.

## MD CELL 3 — "# Seed Random"

## CODE CELL 4 — Seed toàn cục (điểm khác biệt lớn so với GAViKO v1)
- `seed_everything(42)`: seed cho `random`, `numpy`, `torch`, `torch.cuda` (+ all GPU);
  đặt `cudnn.deterministic=True`, `cudnn.benchmark=False` → **reproducible** (v1 không hề set seed).
- `seed_worker` + `g = torch.Generator().manual_seed(42)`: seed cho DataLoader worker (dùng ở cell 9).

## MD CELL 5 — "# Dataset"

## CODE CELL 6 — Hằng số bài toán
`MODE = 'ordinal'`, `NUM_CLASSES = 5`. `MODE` điều khiển cách gộp nhãn ở Dataset.

## CODE CELL 7 — `CustomDataset`
- Nạp `.npz` từ đường dẫn **hard-code**: `/network-volume/hieupt-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/` + `mri_path`.
- Lấy key `'data'`, `np.expand_dims(...,0)` → `(1, 120, 160, 160)`, áp `transforms`, trả `(tensor, label)`.
- **`_process_label(mode)`** — 3 chế độ bài toán (v1 không có):
  - `ordinal`: giữ nguyên 0–4 (5 lớp).
  - `diagnosis`: gộp `0→0 / 1,2→1 / 3,4→2` (3 lớp).
  - `detection`: gộp `0,1→0 / 2,3,4→1` (2 lớp — có/không OA).
  - *Lưu ý:* `NUM_CLASSES` ở cell 6 vẫn cứng =5, không tự đổi theo `MODE`.

## CODE CELL 8 — Transform (torchio) + tải CSV + tạo 3 Dataset
- **Augmentation phong phú hơn v1** (v1 comment tắt phần intensity):
  - `spatial_augment`: `RandomAffine(scales 0.9–1.1, degrees 15, translation 5, p=.5)` + `RandomFlip(axes=0, p=.5)`, bọc `Compose(..., p=0.8)`.
  - `intensity_augment` (**bật thật**, `OneOf(..., p=0.8)`): Noise / BiasField / Blur / Motion / **Gamma** — mỗi cái xác suất 0.2.
  - Kết thúc `RescaleIntensity(0,1)`. Val/test chỉ rescale.
- Tải CSV `/network-volume/hieupt-data/data/unified_xray_mri_label.csv`, tách `subset` = train/val/test, tạo `train_ds/val_ds/test_ds` với `mode=MODE`.

## CODE CELL 9 — DataLoader
- `train_loader`: **batch_size=8**, shuffle=True, num_workers=8, `worker_init_fn=seed_worker`, `generator=g` (deterministic).
- `val_loader`/`test_loader`: batch_size=4, shuffle=False.

## CODE CELL 10 — (comment) sanity-check shape một batch. Không chạy.

## MD CELL 11 — "# DenseTransformer"

## CODE CELL 12 — ★ TOÀN BỘ ĐỊNH NGHĨA MODEL (cell lớn nhất, ~640 dòng)
Đây là cell quan trọng nhất. Gồm các nhóm:

### (a) `AdapterConfig` — bảng công tắc ablation
Khai báo hằng chiến lược 2D→3D + `get_default_config()`:
- `pos_embed_strategy` ∈ {`original` (trilinear), `decomposed` (spatial+temporal tách rời), `decomposed_adapted`}.
- `patch_embed_strategy` ∈ {`replicate` (mean+repeat), `center_weighted` (Gaussian theo depth), `adapted`}.
- `visual_prompt_strategy` ∈ {`none`, `depth`, `full`}.

### (b) Khối cơ bản
`pair()`, `QuickGELU`, `FeedForward` (LN→Linear→GELU→Drop→Linear→Drop), `Attention` (MHSA chuẩn pre-LN,
`to_qkv` bias=False) — **giống hệt backbone ViT của v1** (dùng lại nguyên khối Transformer).

### (c) 3 module thích ứng 2D→3D (v1/v4 chưa có — đặc sản của v3)
- **`DepthPositionAdapter`**: tiêm positional theo **chiều sâu (depth)**. Có `depth_embed` học được `(1,D,dim)`
  cộng broadcast theo H,W, rồi low-rank adapter `Linear(dim→dim/r)→GELU→Linear` với `scale` học được (init 0.1).
- **`PatchEmbedAdapter`**: refine patch-embed bằng **Conv1d depthwise dọc trục depth** (`groups=dim`) +
  channel bottleneck; `scale` init 0 (khởi đầu = identity với backbone).
- **`Visual3DPrompt`**: VPT-style. Mode `depth` (prompt + `depth_gate` softmax chọn slice) hoặc `full`
  (prompt chuẩn). `prompt_proj` zero-init. Prepend prompt vào trước patch tokens → `(B, num_prompts+N, dim)`.

### (d) Attention 3D kiểu CBAM
- `ChannelAttention3D` (avg+max pool 3D → MLP conv 1×1×1 → sigmoid gate),
- `SpatialAttention3D` (avg+max theo channel → conv3d k=7 → sigmoid),
- `CBAM3D` = channel rồi spatial. **Đây chính là các khối được v4 kế thừa** (adapters.py).

### (e) ★ `UnifiedDenseAdapter` — lõi adapter (bản gốc của `DenseConvAdapter` v4)
- **9 mode** (`VALID_MODES`): tổ hợp conv / channel / spatial / cbam → phục vụ ablation.
- **Down-proj 2 tầng**: `down: Linear(input_dim → mid=2·conv_dim)` → `reduce_to_conv: Linear(mid → conv_dim)`.
  (v4 gộp còn **1 tầng** `dim→dp`.)
- **Dense connection = CONCAT window**: nếu `window_size>0` thì `input_dim = D + window·conv_dim`,
  ghép `window` bottleneck (`prev_as`) gần nhất (pad zeros nếu thiếu) vào input **trước** down-proj.
  `window=0` → tắt dense. (v4 đổi sang **weighted-sum có trọng số học được** `DenseBus`.)
- Forward: down → reshape `(B,N,conv_dim)` thành 3D (`_reshape_to_3d`: **CLS reshape `1×1×1` riêng**, patch `(D,H,W)`)
  → `_apply_transformation` (conv/attn theo mode) → reshape lại → dropout → `up: Linear(conv_dim→D)` (**zero-init** → identity lúc đầu).
  Trả `(a_l, up)`: `a_l` là bottleneck để đẩy vào dense, `up` là residual cộng vào dòng chính.
- Có `get_config()`, `count_parameters()` để log ablation.

### (f) `UnifiedDenseTransformer` — Transformer bọc adapter (bản gốc của `DenseBranch` v4)
- Mỗi layer = `[pre_adapter, attn, post_adapter, ff]`. Cho phép `pre_adapter_mode`/`post_adapter_mode` khác nhau.
- **Forward mỗi block** (điểm cốt lõi):
  ```
  x_norm = attn.norm(x);  a_pre, up_pre = pre_ad(x_norm, prev_pre)     # adapter song song ATTENTION
  x = x + attn(x) + up_pre
  x_norm2 = ff.norm(x);   a_post, up_post = post_ad(x_norm2, prev_post) # adapter song song FFN
  x = x + ff(x) + up_post
  ```
  `prev_pre`/`prev_post` là **2 hàng đợi bottleneck riêng** cho 2 trục, cắt giữ tối đa `window` phần tử.
- `get_adapter_stats()`: đếm % tham số adapter/tổng.

### (g) `UnifiedVisionTransformer` — model hoàn chỉnh
- `conv_proj = Conv3d(1→dim, k=stride=(12,16,16))` (patchify 3D).
- **Positional theo `pos_embed_strategy`**:
  - `original`: 1 `pos_embedding (1,1001,dim)`.
  - `decomposed[_adapted]`: tách `pos_embed_spatial (1,H·W,dim)` + `pos_embed_temporal (1,D,dim)`; bản `_adapted` thêm `DepthPositionAdapter`.
- Tùy chọn `patch_adapter` (PatchEmbedAdapter) và `visual_prompt` (Visual3DPrompt).
- `transformer = UnifiedDenseTransformer(...)`, `mlp_head = Linear(dim, num_classes)`.
- **`load_pretrain(pretrain_path)`**: nạp `.pth` ViT (timm-format) và remap key sang cấu trúc `transformer.layers.*`:
  - `blocks→transformer.layers`, `norm1→1.norm`, `attn.qkv→1.to_qkv`, `attn.proj→1.to_out.0`, `norm2→3.norm`, `mlp.fc1→3.net.0`, `mlp.fc2→3.net.3` (chỉ số `1`=attn, `3`=ff trong ModuleList mỗi layer).
  - **Inflation patch-embed**: `smart_kernel_inflation` (Gaussian center-weighted theo depth) nếu `center_weighted`,
    ngược lại `mean_kernel_replicate` (sum channel + repeat/depth). *Lưu ý:* dùng `.sum(dim=1)` (không phải mean như v1).
  - **Pos-embed**: `original`→`interpolate_pos_embedding_3d` (trilinear 14³→10³); `decomposed`→`resize_pos_embed` (bicubic 2D 14×14→10×10) cho spatial, temporal init 0.
  - Nạp `strict=False`.
- **`_freeze_pretrained_and_enable_adapters()`**: freeze tất cả, chỉ mở `requires_grad` cho key chứa
  adapter/down/reduce/up/gate/conv3d/channel_attn/spatial_attn/pre_act/post_act/pos_embed_temporal/pos_adapter/patch_adapter/visual_prompt/... và `mlp_head`. In % trainable.
- **`train(mode)`** override: giữ backbone (`transformer`, `conv_proj`, dropout) ở `eval()`, chỉ adapter + head ở train (giống cơ chế v1).
- **`forward`**: conv_proj → flatten → (patch_adapter) → (visual_prompt) → cộng positional theo strategy
  (decomposed: reshape `b (d h w) c → b d (h w) c`, cộng spatial + temporal, tuỳ chọn pos_adapter) →
  prepend CLS → dropout → transformer → pool (`cls` lấy token 0) → `mlp_head`.
- `get_model_summary()`: gom config + adapter stats để log.

### (h) Helper ablation
- `create_ablation_configs()`: sinh config cho 9 mode + vài tổ hợp pre/post bất đối xứng.
- `create_2d_to_3d_ablation_configs()`: sinh config quét pos/patch/prompt strategies.
- `run_ablation_study(ablation_id)`: in danh sách config và trả về config theo id.

## CODE CELL 13 — `create_model(config)`
Khởi tạo `UnifiedVisionTransformer` với **hyperparam cứng**: ViT-B (dim 768, depth 12, heads 12, mlp 3072),
`freeze_vit=True`, `conv_dim=16`, **`window=12`** (dense full-depth), `dropout_adapter=0.3`,
`pretrain_path=.../vit_base_patch16_224_in21k.pth`. **Chiến lược mặc định**: `pos_embed='original'`,
`patch_embed='replicate'`, `visual_prompt='none'` → tức các module 2D→3D được **định nghĩa nhưng chưa bật**
trong lần chạy này (chỉ dùng adapter conv dense). In model summary (% tham số adapter).

## CODE CELL 14 — Khởi tạo model
`config = run_ablation_study(ablation_id=11)` → lấy config thứ 11 trong danh sách (một tổ hợp mode adapter);
`model = create_model(config); model.to(device)`.

## MD CELL 15 — "# Define Loss"

## CODE CELL 16 — Loss
`from focal_loss.focal_loss import FocalLoss` (package ngoài); `criterion = FocalLoss(gamma=1.2)`.
Có dòng `alpha` (class weights `[2.65,5.39,3.83,7.03,29.67]`) **bị comment** — tức không dùng trọng số lớp.
**Vẫn là phân loại softmax 5 lớp, chưa phải CORN/ordinal-regression** dù `MODE='ordinal'`.

## CODE CELL 17 — (comment) `LabelSmoothingFocalLoss`
Bản loss thử nghiệm (label smoothing + focal) — **để nguyên dạng comment**, không dùng.

## CODE CELL 18 — Optimizer + Scheduler
- `trainable_params` = tham số `requires_grad`.
- `Adam(lr=1e-4)`.
- `OneCycleLR(max_lr=3e-4, total_steps=steps·30, pct_start=0.2, div_factor=10, final_div_factor=1000, anneal='cos', three_phase=False)`.
  (v1 dùng `pct_start=0.3`; ở đây 0.2.)

## MD CELL 19 — "# Training Setup"

## CODE CELL 20 — Thư mục lưu + logging
`save_dir='/network-volume/hieupt-data/output/dt11_hieupt_v3'`; cấu hình `logging` ghi file `training_log.txt` + console.

## CODE CELL 21 — `TrainingState`
Object theo dõi: `val_acc_max`, `val_kappa_max`, `epoch_since_improvement`, các history (loss/acc/kappa/lr),
`best_epoch`, `best_model_path`. Tạo instance `state`.

## CODE CELL 22 — (comment) tiện ích lưu/nạp **chỉ trainable params**
Bản save nhẹ (chỉ tham số học được) — để comment. (Bản thực dùng ở cell 23 **lưu toàn bộ** state_dict.)

## CODE CELL 23 — Checkpoint utils (đầy đủ hơn v1 nhiều)
- **`save_checkpoint(...)`**: lưu **toàn bộ** state_dict (cả frozen) + optimizer + scheduler + epoch +
  train/val metrics + danh sách tên trainable (chỉ để tham khảo). Dùng `atomic_save` (ghi `.tmp` rồi `os.replace`).
  *Khác v1:* v1 chỉ lưu tham số trainable; v3 lưu full → file to nhưng self-contained.
- **`load_checkpoint(...)`**: nạp full state_dict, in missing/unexpected keys.
- **`resume_training(...)`**: khôi phục model + optimizer + scheduler + `start_epoch` để train tiếp.

## CODE CELL 24 — Metric & plot utils (per-epoch)
- `compute_metrics`: accuracy, **quadratic kappa**, confusion matrix, per-class accuracy.
- `log_metrics`: in loss/acc/kappa/per-class ra console + file.
- `plot_training_curves`: 4 subplot (loss / acc / kappa / lr).
- `plot_confusion_matrix`: heatmap seaborn (raw hoặc normalized).

## CODE CELL 25 — `train_one_epoch` & `validate`
- **`train_one_epoch`**: `model.train()`, mỗi batch: `optimizer.zero_grad` → `logits=model(x)` →
  **`loss = criterion(Softmax(logits), labels)`** (áp softmax trước loss) → `backward` →
  `clip_grad_norm_(1.0)` → `optimizer.step()` → `scheduler.step()` (nếu không phải ReduceLROnPlateau).
  Trả `(epoch_loss, metrics)`. *Không dùng AMP/autocast, không fp16.*
- **`validate`**: `model.eval()`, `no_grad`, cùng cách tính loss/metric.

## CODE CELL 26 — `train(...)` — vòng huấn luyện chính
- Vòng epoch: train → validate → (ReduceLROnPlateau step nếu có) → ghi history → log.
- **Early stopping** theo `early_stop_metric` ∈ {`accuracy`, `kappa`, `val_loss`}; `patience`.
- Khi cải thiện: lưu `model_epoch{E}_{metric}{val}.pt` **và** `best.pt`, vẽ confusion matrix normalized.
- Lưu training curves mỗi 5 epoch; lưu checkpoint định kỳ mỗi 10 epoch; log thời gian mỗi epoch.
- Kết thúc in best acc/kappa + đường dẫn best model; trả `state`.

## MD CELL 27 — "# GPU Usage"

## CODE CELL 28 — (comment) `measure_peak_gpu_memory_one_epoch`
Đo peak VRAM 1 epoch, có nhánh AMP (`autocast` + `GradScaler`). **Để comment**, không chạy trong luồng chính.
(Đáng chú ý: đây là chỗ duy nhất đề cập AMP — nhưng train thật ở cell 25/26 **không** dùng AMP.)

## MD CELL 29 — "# Trainer"

## CODE CELL 30 — ★ CHẠY TRAIN
Gọi `train(..., num_epochs=30, patience=10, save_dir=save_dir, early_stop_metric='accuracy')`.
In best val accuracy / kappa / đường dẫn best model.

## MD CELL 31 — "# Evaluation Utils"

## CODE CELL 32 — Bộ đánh giá test toàn diện (phong phú hơn `eval.py` v1)
- **`evaluate_model`**: chạy test, thu logits/probs/preds, gọi `compute_comprehensive_metrics`.
- **`compute_comprehensive_metrics`** — nhiều metric:
  - Phân loại: accuracy; **kappa quadratic/linear/unweighted**; precision/recall/F1 (macro + weighted + per-class); confusion matrix; per-class accuracy.
  - **Ordinal**: MAE, MSE, RMSE, **off-by-one accuracy** (đúng hoặc lệch ≤1 grade).
  - Confidence: avg/std confidence, confidence khi đúng/sai.
  - **Calibration**: ECE (`compute_ece`, 10 bins).
  - **AUC** one-vs-rest per-class + macro.
- **`compute_ece`**: Expected Calibration Error.
- **Hàm vẽ**: `plot_confusion_matrix_detailed` (raw+normalized), `plot_per_class_metrics` (bar P/R/F1),
  `plot_error_distribution` (histogram + boxplot lỗi theo lớp), `plot_confidence_analysis`
  (phân bố confidence, correct-vs-incorrect, **reliability diagram**, confidence theo lớp),
  `plot_roc_curves` (ROC OvR mỗi lớp).
- **`print_evaluation_report`** / **`save_results_to_csv`**: in báo cáo đầy đủ + xuất CSV per-class.
- **`run_full_evaluation`**: pipeline gộp: evaluate → in report → lưu CSV → sinh toàn bộ hình.

## CODE CELL 33 — ★ ĐÁNH GIÁ TRÊN TEST
Nạp `best.pt` bằng `load_checkpoint`, in val acc/kappa của checkpoint, rồi
`run_full_evaluation(..., test_loader, save_dir=.../test_evaluation, model_name='dt')`.
In kết quả cuối: accuracy / kappa / MAE trên test.

---

## Bảng ánh xạ nhanh cell → khối v4 tương ứng (để đọc so sánh)

| Cell v3 | Thành phần | Tương ứng ở v4 (`eviko_conv/`) |
|---|---|---|
| 12(d) `ChannelAttention3D`/`SpatialAttention3D`/`QuickGELU` | attn 3D CBAM | [adapters.py](code/eviko_conv/adapters.py) — kế thừa gần nguyên |
| 12(e) `UnifiedDenseAdapter` | lõi adapter conv-bypass | `DenseConvAdapter` — down 1 tầng, thêm `MultiScaleConv3d` reparam |
| 12(e) concat-window (`prev_as`, `input_dim=D+window·conv_dim`) | cơ chế dense | `DenseBus` weighted-sum học được + prune ([dense.py](code/eviko_conv/dense.py)) |
| 12(f) `UnifiedDenseTransformer` | runner pre/post adapter | `DenseBranch` (state `history` reset mỗi forward) |
| 12(g) `UnifiedVisionTransformer` + `load_pretrain` + strategies | backbone + 2D→3D | **chưa port sang v4** (docstring v4: "BackboneAdapter đợt sau") |
| 12(c) `DepthPositionAdapter`/`PatchEmbedAdapter`/`Visual3DPrompt` | chiến lược 2D→3D | **chưa có ở v4** |
| 16 `FocalLoss` (softmax 5 lớp) | loss | v4 dự định thay bằng **CORN** (chưa có) |
| 13 `conv_dim=16`, `window=12` | hyperparam | `DenseAdapterCfg.dp=16`, `dense_mode='full'` |

## Khác biệt chính v3 vs v1 (GAViKO) — tóm tắt
- v3 **bỏ** cơ chế VPT-prompt + LLSA + CGPR của v1; thay bằng **conv-bypass dense adapter** (pre/post mỗi block).
- v3 **có seed** đầy đủ, **augmentation intensity bật thật**, **3 chế độ nhãn** (ordinal/diagnosis/detection).
- v3 **eval phong phú** (MAE/off-by-one/ECE/reliability/ROC) so với v1 (chỉ acc/kappa/AUC).
- v3 lưu **full checkpoint** (resume được) thay vì chỉ trainable như v1.
- Điểm chung: cùng backbone ViT-B/16 inflation 2D→3D, freeze backbone, head Linear softmax 5 lớp, FocalLoss(gamma=1.2), OneCycleLR + Adam.

## Rủi ro / điểm cần lưu ý ở v3
1. **`criterion(Softmax(logits), labels)`** (cell 25/32): đưa xác suất đã softmax vào FocalLoss — cần chắc
   `FocalLoss` của package kỳ vọng prob (không phải logit), nếu không sẽ double-softmax. Kiểm tra impl của `focal_loss.focal_loss`.
2. **`NUM_CLASSES` cứng = 5** không đổi theo `MODE` (diagnosis=3/detection=2 sẽ lệch head) — chỉ đúng khi `MODE='ordinal'`.
3. **Đường dẫn hard-code** `/network-volume/hieupt-data/...` (data, pretrain, output) — phải chỉnh khi chạy nơi khác.
4. Các module **2D→3D (pos decomposed / patch adapter / visual prompt) định nghĩa nhưng KHÔNG bật** ở lần chạy mặc định (cell 13) → muốn dùng phải đổi strategy.
5. `pywt` import thừa; nhiều cell để dạng comment (loss thử nghiệm, đo VRAM, save nhẹ) — dễ gây nhiễu khi đọc.
6. **Chưa phải CORN** dù xử lý bài toán ordinal — đây là khoảng trống v4 định lấp.

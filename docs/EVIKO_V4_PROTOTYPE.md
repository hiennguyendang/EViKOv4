# EViKO v4 — Prototype `eviko_conv/` (mô tả chuyên sâu)

> Package **`code/eviko_conv/`** là EViKO v4 (của bạn): **lõi conv-bypass dense adapter** đã tách thành
> module sạch + unit test, refactor từ v3 (`EviKo_V3.ipynb`). Hiện **mới xong phần lõi dense** — chưa có
> backbone/head/train (docstring ghi "CORN / CLS-gating / VPT / BackboneAdapter đợt sau",
> [__init__.py:8](code/eviko_conv/__init__.py#L8)).
>
> Bối cảnh phả hệ v1/v3/v4: xem [ARCHITECTURE.md](ARCHITECTURE.md) mục "Phả hệ phiên bản" + mục D.
> Đối chiếu từng cell của v3: xem [EVIKO_V3_NOTEBOOK.md](EVIKO_V3_NOTEBOOK.md).

---

## 0. Ý tưởng & 3 quyết định thiết kế đã chốt

**Ý tưởng chung (kế thừa v3):** với mỗi block của ViT frozen, gắn 2 adapter conv-bypass chạy **song song**:
`pre` (song song self-attention) và `post` (song song FFN). Mỗi adapter: `down-project → reshape lưới 3D →
conv 3D + attention → up-project (zero-init) → cộng vào residual dòng chính`. Các adapter được **nối liên tầng**
(dense) qua một "bus" bottleneck.

**3 quyết định chốt so với v3** (docstring [adapters.py:3-7](code/eviko_conv/adapters.py#L3)):
- **(a)** Bus **chỉ mang 1000 patch token** (bỏ CLS). CLS đi riêng theo dòng residual.
- **(b)** Bottleneck đẩy lên bus = `a` (**sau** conv+attn), append sau khi đã cộng `dense_in`.
- **(c)** Down `768→dp` **gộp 1 tầng** (bỏ tầng trung gian 32 của v3 — v3 có `down→mid→reduce`).

**Nâng cấp lớn nhất so với v3:** cơ chế liên tầng đổi từ **concat-window cố định** (v3) sang
**weighted-sum có trọng số học được + prune được** (`DenseBus`), và conv đơn k=3 (v3) đổi sang
**multi-scale dilated gập được thành 1 conv k=7 khi inference** (`MultiScaleConv3d`).

---

## 1. Cấu trúc package

```
code/eviko_conv/
├── __init__.py        # export API công khai; ghi chú roadmap "đợt sau"
├── config.py          # DenseAdapterCfg — dataclass hyperparam + validate()
├── adapters.py        # khối cơ bản + lõi adapter 1 layer (DenseConvAdapter)
├── dense.py           # cơ chế liên tầng (DenseBus) + runner 1 trục (DenseBranch)
└── tests/
    ├── __init__.py
    └── test_dense.py  # 7 self-test, chạy độc lập không cần data/backbone
```

Đồ thị phụ thuộc: `config` ← `adapters` ← `dense` ← `tests`. `__init__` gom tất cả.
Chạy test: `cd code && python -m eviko_conv.tests.test_dense` ([test_dense.py:3](code/eviko_conv/tests/test_dense.py#L3)).

---

## 2. `config.py` — `DenseAdapterCfg`

Dataclass gom mọi siêu tham số ([config.py:6-48](code/eviko_conv/config.py#L6)). Các nhóm:

| Trường | Mặc định | Ý nghĩa |
|---|---|---|
| `depth` | 12 | số layer ViT |
| `dim` | 768 | D — chiều embedding backbone |
| `patch_grid` | `(10,10,10)` | lưới patch → `n_patch()=1000`. CLS nằm **ngoài** lưới → tổng token `N=1+1000` |
| `dp` | 16 | **chiều bottleneck** = chiều bus chạy. Sweep: 16 mặc định, 24–32 nếu underfit |
| `dropout` | 0.1 | dropout trên dòng residual |
| `conv_scales` | `(1,2,3)` | dilation 3 nhánh Conv3d k=3 → reparam thành 1 conv k=7 |
| `channel_reduction` | 2 | reduction cho channel-attn (pre-adapter) |
| `spatial_kernel` | 7 | kernel cho spatial-attn (post-adapter) |
| `dense_mode` | `'full'` | `{none, adjacent, full}` — phạm vi liên tầng |
| `dense_mix` | `'weighted_sum'` | `{weighted_sum, concat}` — concat = nhánh ablation/legacy (giống v3) |
| `dense_W_init` | `'zeros'` | `zeros`→softmax uniform; `favor_adjacent`→thiên vị link gần |
| `dense_sparsify` / `_thresh` | `False` / `0.05` | prune link W nhỏ sau train |
| `deploy` | `False` | `True`→dùng conv k=7 đã reparameterize (inference) |

- `n_patch()` = tích `patch_grid` = 1000 ([config.py:39](code/eviko_conv/config.py#L39)).
- `validate()` assert các enum hợp lệ + `dp,dim,depth>0` ([config.py:43](code/eviko_conv/config.py#L43)).

---

## 3. `adapters.py`

### 3.1 Khối cơ bản
- **`QuickGELU`** ([adapters.py:16](code/eviko_conv/adapters.py#L16)): `x·sigmoid(1.702x)`.
- **`ChannelAttention3D`** ([adapters.py:23](code/eviko_conv/adapters.py#L23)): CBAM channel-attn. `AdaptiveAvgPool3d(1)` + `AdaptiveMaxPool3d(1)` → MLP conv 1×1×1 (giảm rồi phục hồi kênh) → cộng → sigmoid → nhân vào `x`. Dùng cho **pre-adapter**.
- **`SpatialAttention3D`** ([adapters.py:50](code/eviko_conv/adapters.py#L50)): CBAM spatial-attn. Nối `[mean, max]` theo kênh → `Conv3d(2→1, k=7)` → sigmoid → nhân vào `x`. Dùng cho **post-adapter**.

### 3.2 `MultiScaleConv3d` — conv đa tỉ lệ gập được ([adapters.py:69-121](code/eviko_conv/adapters.py#L69))
- 3 nhánh `Conv3d(dp,dp,k=3, dilation=d)` với `d∈{1,2,3}`, **cộng lại** (forward). Vì thuần tuyến tính (không BN) nên gập được.
- **`reparameterize()`** ([adapters.py:95](code/eviko_conv/adapters.py#L95)): gập 3 nhánh dilated k=3 thành **1 `Conv3d` k=7** (tâm=3). Với dilation `d`, các tap k=3 rơi vào chỉ số `{3-d,3,3+d}` trong lưới 7³; cộng trọng số (trùng ở tâm) + cộng bias. Cache vào `self.deployed`; forward sau đó dùng thẳng conv gập.
- **Vì sao k=7:** `max(2d+1)=7` với `d=3` — đủ phủ receptive field trên lưới 10³ mà infer chỉ 1 conv.
- ✅ Test #1 xác nhận `fused ≡ Σ nhánh` (allclose 1e-5) ([test_dense.py:46](code/eviko_conv/tests/test_dense.py#L46)).

### 3.3 `DenseConvAdapter` — lõi adapter 1 layer ([adapters.py:127-205](code/eviko_conv/adapters.py#L127))
Bản gọn của `UnifiedDenseAdapter` (v3). Thành phần:
- `down = Linear(dim + extra_in → dp)` — **1 tầng** (quyết định (c)). `extra_in>0` chỉ khi `dense_mix='concat'`.
- `act = QuickGELU`, `conv = MultiScaleConv3d(dp)`, `up = Linear(dp → dim)` **zero-init**, `drop = Dropout`.
- `attn`: `ChannelAttention3D` nếu `branch='pre'`, `SpatialAttention3D` nếu `branch='post'` ([adapters.py:152-155](code/eviko_conv/adapters.py#L152)).
- `_init_weights` ([adapters.py:161](code/eviko_conv/adapters.py#L161)): down Xavier, **up zero** → output=0 tại init → **model ≡ backbone frozen** lúc khởi tạo (✅ test #2).

**`forward(x_norm, dense_in=None, concat_prev=None) → (up, bottleneck_patch)`** ([adapters.py:177](code/eviko_conv/adapters.py#L177)):
1. Nếu `concat_prev` (nhánh concat): ghép prev (chỉ patch, CLS-slot=0) vào `x_norm` trước down.
2. `g = act(down(x_norm))` → tách `cls_g` (token 0) và `patch_g` (1000 patch).
3. Nếu `dense_in` (nhánh weighted_sum): `patch_g += dense_in` **sau down, trước conv** (giữ dim cố định = dp).
4. Patch: reshape `(B,1000,dp)→(B,dp,10,10,10)` → `attn(conv(...))` → reshape lại `a_patch (B,1000,dp)`.
   CLS: xử lý riêng qua conv+attn ở lưới `1×1×1` → `a_cls (B,1,dp)`.
5. `a = cat([a_cls, a_patch])`; `up = up(drop(a))` (B,N,dim). Trả `(up, a_patch)` — `a_patch` là bottleneck đẩy lên bus (quyết định (a),(b)).

**Shape chuẩn:** `x_norm (B, N=1001, dim)` → `up (B,1001,dim)`, `bottleneck (B,1000,dp)`.

---

## 4. `dense.py` — cơ chế liên tầng

### 4.1 `DenseBus` — trọng số liên tầng học được ([dense.py:17-72](code/eviko_conv/dense.py#L17))
Chỉ dùng khi `dense_mix='weighted_sum'`.
- `W`: `nn.Parameter(L,L)` — hàng `ℓ` = trọng số trên các layer `j<ℓ` (tam giác dưới). `tri_mask` (tril, diag=-1) + `prune_mask` là buffer.
- `dense_W_init='favor_adjacent'` → cộng 1.0 vào đường chéo dưới sát (thiên vị link gần) ([dense.py:32](code/eviko_conv/dense.py#L32)).
- **`W chỉ học ở `mode='full'`** — mode khác `W.requires_grad_(False)` để param-count trung thực ([dense.py:39](code/eviko_conv/dense.py#L39)).
- **`mix_in(history, layer_idx)`** ([dense.py:42](code/eviko_conv/dense.py#L42)) — trả `dense_in (B,1000,dp)` hoặc `None`:
  - `none` / layer 0 / history rỗng → `None`.
  - `adjacent` → `history[-1]` (chỉ layer liền trước).
  - `full` → softmax(W hàng ℓ, có mask tam giác + prune) rồi tổng có trọng số các bottleneck lịch sử.
- **`get_weight_matrix()`** ([dense.py:59](code/eviko_conv/dense.py#L59)): ma trận softmax (L,L) để vẽ heatmap; hàng 0 & tam giác trên = NaN. ✅ test #5.
- **`apply_sparsify(thresh)`** ([dense.py:67](code/eviko_conv/dense.py#L67)): prune (set 0) link có softmax `< thresh` (gọi **sau** train), softmax tự chuẩn hoá lại. ✅ test #6.

### 4.2 `DenseBranch` — quản 1 trục (pre hoặc post) ([dense.py:75-153](code/eviko_conv/dense.py#L75))
Bản gọn của `UnifiedDenseTransformer` (v3), nhưng chỉ **1 trục** (v3 làm cả pre+post trong 1 class).
- `__init__`: `validate()` cfg; tạo `adapters = ModuleList([DenseConvAdapter]*depth)`; `bus = DenseBus` nếu weighted_sum, else `None`.
  - Với `concat`: `K = 1 (adjacent) | depth-1 (full)`, `extra_in = K*dp` (adapter down phình thêm) ([dense.py:96-101](code/eviko_conv/dense.py#L96)).
- **`layer(layer_idx, x_norm, history) → up`** ([dense.py:134](code/eviko_conv/dense.py#L134)) — hàm gọi mỗi block:
  1. `_compute_inputs`: weighted_sum→`bus.mix_in(...)`; concat→`_build_concat(...)` (ghép K bottleneck gần nhất, pad zeros).
  2. `up, bottleneck = adapters[layer_idx](x_norm, dense_in, concat_prev)`.
  3. Nếu `mode!='none'`: `history.append(bottleneck)` rồi `_trim` (adjacent chỉ giữ 1 phần tử — FIX#1, ✅ test #7).
- **`history` là state NGOÀI** (truyền vào, reset mỗi forward) → reentrant-safe ([dense.py:78-82](code/eviko_conv/dense.py#L78)).
- `get_weight_matrix()`, `apply_sparsify()`, `reparameterize()` (gập conv mọi adapter) — tiện ích diễn giải/deploy.

**Cách ráp vào 1 block ViT** (mẫu trong docstring [dense.py:78-82](code/eviko_conv/dense.py#L78)):
```python
hist = []                              # reset mỗi forward
up = branch.layer(l, x_norm, hist)     # x_norm = LN(x)
x = x + sublayer(x) + up               # sublayer = attn (pre) hoặc ffn (post)
```

---

## 5. `test_dense.py` đọc như "spec sống" ([test_dense.py](code/eviko_conv/tests/test_dense.py))

7 test = 7 bất biến tác giả cam kết (dùng lưới nhỏ `depth=6, dim=64, dp=8, grid=(4,4,4)`):

| # | Test | Bất biến |
|---|---|---|
| 1 | `test_reparameterize` | conv gập k=7 ≡ tổng 3 nhánh dilated (mọi shape gồm 1×1×1 của CLS) |
| 2 | `test_identity_at_init` | mọi `up==0` tại init → model ≡ backbone frozen |
| 3 | `test_shapes` | pre/post × {none,adjacent,full} × {weighted_sum,concat}: `up (B,N,dim)`, `bottleneck (B,1000,dp)` |
| 4 | `test_param_count` | weighted_sum(full) **nhẹ hơn** concat(full) (down giữ 768 vs phình K·dp) |
| 5 | `test_heatmap` | `W (L,L)`, mỗi hàng ℓ>0 softmax sum=1 trên `j<ℓ`; tam giác trên = 0/NaN |
| 6 | `test_sparsify` | prune link nhỏ → `mix_in` vẫn chạy, hàng còn lại chuẩn hoá lại |
| 7 | `test_adjacent_history_trim` | adjacent giữ history tối đa 1 phần tử |

→ Đọc file này **trước** khi đọc prose: nó cho biết đầu vào/đầu ra kỳ vọng và các quyết định (a)(b)(c) bằng ví dụ chạy được.

---

## 6. v4 còn THIẾU gì (roadmap port từ v3)

v4 hiện là **thư viện adapter rời**, chưa chạy end-to-end. Cần bổ sung (đối chiếu [EVIKO_V3_NOTEBOOK.md](EVIKO_V3_NOTEBOOK.md)):

1. **Backbone model bọc quanh** — như `UnifiedVisionTransformer` (v3 cell 12g): `conv_proj` Conv3d + pos-embed + `load_pretrain` (remap timm + inflation) + freeze + ráp `DenseBranch(pre)` & `DenseBranch(post)` vào mỗi block.
2. **Head + loss** — Linear softmax (như v3) **hoặc CORN** (đích mới của v4, chưa có).
3. **Pipeline train/eval** — port `train`/`validate`/`evaluate_model` + metric ordinal (QWK/MAE/off-by-one/ECE/ROC) từ v3 cell 25/26/32.
4. **(tùy chọn) chiến lược 2D→3D** — `DepthPositionAdapter`/`PatchEmbedAdapter`/`Visual3DPrompt` từ v3 cell 12c nếu muốn giữ ablation.

**Ranh giới cần giữ:** `DenseBranch`/`DenseConvAdapter` là **lớp thích ứng downstream** — KHÔNG trộn vào backbone
đẳng hướng nếu sau này muốn tách encoder để SSL-pretrain (xem [ARCHITECTURE.md](ARCHITECTURE.md) mục E).

---

## 7. Rủi ro / điểm cần để mắt

1. **Chưa nối end-to-end** — không có class model/train ⇒ chưa thể verify độ chính xác trên data, chỉ có unit-test shape/số học.
2. **CLS qua conv `1×1×1`** ([adapters.py:199](code/eviko_conv/adapters.py#L199)): conv k=3/k=7 trên lưới `1×1×1` chủ yếu tác động qua padding — cần cân nhắc ý nghĩa (khác với patch trên lưới 10³).
3. **`deploy`/`reparameterize` một chiều**: sau khi `reparameterize()` cache `deployed`, không có hàm huỷ để quay lại train — nhớ chỉ gập khi inference.
4. **concat = nhánh legacy** (giống v3): chỉ giữ cho ablation; nhánh chính là `weighted_sum`. Đừng nhầm mặc định.
5. **`patch_grid` phải khớp backbone thật** (`10³=1000`): chưa có assert liên kết với `image/patch size` như v3 — dễ sai nếu đổi độ phân giải.

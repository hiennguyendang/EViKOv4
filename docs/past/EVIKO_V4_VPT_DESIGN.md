# EViKO v4 — Thiết kế: Context-Aware Visual Prompting trên ConvPass (CA-VPT)

> **Mục đích tài liệu:** spec đủ chi tiết để **Fable implement** mà không phải suy diễn lại. Đây là thiết kế,
> CHƯA code. Tất cả là **opt-in, mặc định TẮT** → lõi dense (`config.py`/`adapters.py`/`dense.py` + 7 unit-test)
> và mọi run hiện tại KHÔNG đổi hành vi. Mốc tham chiếu: v3 SOTA acc 65.71%. Xem [EVIKO_V4_LIVE_RESULTS.md](EVIKO_V4_LIVE_RESULTS.md),
> [EVIKO_SESSION_SUMMARY.md](EVIKO_SESSION_SUMMARY.md).

---

## 0. TL;DR
Thêm **Visual Prompt Tuning context-aware** vào spine ConvPass v4: mỗi layer chèn `M` prompt-token vào
self-attention của ViT frozen (VPT-deep), nhưng prompt **không tĩnh** — chúng được **sinh ra từ bottleneck
context của chính ConvPass/DenseBus** cho từng input. Tái dùng down/up-proj của adapter → cực nhẹ (~40K param).
Ba biến thể nguồn context để so sánh: `densebus | local | both`.

---

## 1. Bối cảnh — kiến trúc hiện tại (đọc để biết hook ở đâu)

**Token:** `[CLS] + 1000 patch` (lưới 10³), dim `D` (3DINO ViT-L: D=1024, L=24).

**Vòng forward mỗi block** — `model.py::EvikoConvModel.forward` (dòng ~105–118):
```python
for l, blk in enumerate(bb.blocks):
    xn = blk.norm1(x)
    a  = blk.attn(xn)                       # <-- MHSA frozen; ĐÂY là chỗ tiêm prompt
    if blk.ls1 is not None: a = blk.ls1(a)
    active = self.use_adapter and (l in self._adapter_active)
    up_pre = self.pre.layer(l, xn, hist_pre) if active else 0
    x = x + a + up_pre
    xn2 = blk.norm2(x)
    m   = blk.mlp(xn2)
    if blk.ls2 is not None: m = blk.ls2(m)
    up_post = self.post.layer(l, xn2, hist_post) if active else 0
    x = x + m + up_post
```

**ConvPass adapter** — `adapters.py::DenseConvAdapter.forward(x_norm, dense_in, concat_prev) -> (up, a_patch)`:
- `g = QuickGELU(down(x_norm))` với `down: Linear(D -> dp)` (dp=16).
- patch qua `MultiScaleConv3d` + CBAM-attn → `a_patch (B, n_patch, dp)` = **bottleneck đẩy lên bus**.
- `up = up(drop(a)) * scale`, `up: Linear(dp -> D)`, **zero-init → identity tại init**.

**DenseBus** — `dense.py::DenseBus.mix_in(history, layer_idx)`: trả `dense_in (B, n_patch, dp)` = tổ hợp
softmax(W) các bottleneck layer trước (chỉ ở `dense_mode='full'`; `adjacent` = `history[-1]`; `none` = None).
`DenseBranch.layer(l, x_norm, history)` chạy adapter, **append `a_patch` vào history**, trả `up`.

> **Điểm mấu chốt để tái dùng:** sau `self.pre.layer(l, xn, hist_pre)`, phần tử `hist_pre[-1]` **chính là**
> `a_patch` của layer l (khi dense_mode≠none). Và `dense_in` của layer l = `bus.mix_in(history_before_l, l)`.
> Đây là 2 nguồn "context" ta sẽ dùng — lấy được mà gần như KHÔNG phải sửa `dense.py`.

---

## 2. VPT là gì + "context-aware" nghĩa gì
- **VPT-deep gốc:** ở mỗi layer, chèn `M` token học được `P ∈ R^{M×D}` vào chuỗi trước attention:
  `attn([P; xn])`, lấy lại phần token thật, bỏ prompt. Cho MHSA frozen thêm key/value học được. **P TĨNH** —
  cùng prompt cho mọi ảnh.
- **Context-aware (mục tiêu):** `P` **sinh theo input** — `P = f(context(x))`. Ở đây `context` lấy từ chính
  đặc trưng bệnh nhân đã được ConvPass/DenseBus nén lại → prompt "hiểu" ảnh hiện tại.

**Vì sao bổ trợ ConvPass (không trùng):** ConvPass **sửa token cũ** (nhánh residual song song); VPT **thêm
token mới vào attention** (cấp key/value mới cho MHSA frozen). Hai trục can thiệp khác nhau → kỳ vọng cộng hưởng.

---

## 3. Thiết kế cơ chế (CA-VPT)

### 3.1 Module mới: `VptPromptGen` (đặt trong `model.py` hoặc file mới `vpt.py`)
Sinh prompt cho 1 layer từ context vector. Tham số hoá theo layer (per-layer anchor + generator).

```python
class VptPromptGen(nn.Module):
    """Sinh M prompt-token context-aware cho VPT-deep, tái dùng up-proj của ConvPass.
       ctx_dim = dp (local hoặc densebus) hoặc 2*dp (both)."""
    def __init__(self, depth, dp, dim, M, ctx_dim, up_proj):
        super().__init__()
        self.M, self.dp, self.dim = M, dp, dim
        self.P_base = nn.Parameter(torch.zeros(depth, M, dp))   # anchor tĩnh per-layer (ở dp)
        self.W_gen  = nn.ModuleList([nn.Linear(ctx_dim, M*dp) for _ in range(depth)])  # phần động
        self.up     = up_proj          # TÁI DÙNG adapter.up (dp->D) — dùng chung, hoặc tạo riêng (xem §6)
        for lin in self.W_gen:
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)   # init 0 -> prompt = up(P_base)=0

    def forward(self, l, ctx):                 # ctx: (B, ctx_dim)
        delta = self.W_gen[l](ctx).view(-1, self.M, self.dp)      # (B, M, dp)
        p_bott = self.P_base[l].unsqueeze(0) + delta              # (B, M, dp)
        return self.up(p_bott)                                    # (B, M, D)
```

### 3.2 Context vector `ctx` — 3 BIẾN THỂ (flag `--vpt_ctx`)
Tính SAU khi chạy pre-adapter của layer l (đã có `hist_pre`). `attn_pool` = pooling có trọng số học được
(1 Linear dp→1 + softmax trên n_patch) hoặc mean-pool đơn giản (chốt ở §9).

| `--vpt_ctx` | ctx (trước pool) | ctx_dim | Ý nghĩa / story |
|---|---|---|---|
| `local`    | `hist_pre[-1]` = a_patch layer l | dp | prompt theo bottleneck **layer hiện tại**. Chạy được cả khi dense off. |
| `densebus` | `dense_in` layer l = `bus.mix_in(hist_pre[:-1], l)` | dp | prompt điều kiện hoá bởi **trộn cross-layer** → buộc VPT vào đóng góp DenseBus (story mạnh nhất). Cần dense_mode≠none. |
| `both`     | `concat(local, densebus)` | 2·dp | nhiều thông tin hơn; khó tách đóng góp riêng. |

```python
# trong forward, sau: up_pre = self.pre.layer(l, xn, hist_pre)
if self.use_vpt and active:
    a_local = hist_pre[-1]                                   # (B, n_patch, dp)
    if self.vpt_ctx in ("densebus","both"):
        d_in = self.pre.bus.mix_in(hist_pre[:-1], l)         # (B, n_patch, dp) | None
        d_in = a_local if d_in is None else d_in             # fallback layer 0 / none
    ctx_src = {"local": a_local, "densebus": d_in,
               "both": torch.cat([a_local, d_in], -1)}[self.vpt_ctx]
    ctx = self.vpt_pool(ctx_src)                             # (B, ctx_dim)  attn/mean pool trên n_patch
    P = self.vpt_gen(l, ctx)                                 # (B, M, D)
    a = blk.attn(torch.cat([P, xn], dim=1))[:, self.M:, :]   # TIÊM: MHSA đọc prompt, bỏ prompt
    if blk.ls1 is not None: a = blk.ls1(a)                   # (tính lại a có prompt; thay a cũ)
```
> Lưu ý thứ tự: khi bật VPT, **thay** dòng `a = blk.attn(xn)` gốc bằng bản có prompt. Nhưng `dense_in`/`hist_pre`
> đến từ pre.layer đã chạy trên `xn` gốc (đúng — adapter không nhìn prompt). Prompt chỉ ảnh hưởng nhánh `a` (attention).

### 3.3 Bỏ prompt sau mỗi layer (VPT-deep)
Prompt KHÔNG nối vào `x` (không tăng số token của dòng residual). Chúng chỉ sống trong 1 lần gọi `blk.attn`
rồi bị cắt (`[:, M:]`). Layer sau sinh prompt mới. → số token dòng chính luôn = 1001, mọi thứ khác nguyên vẹn.

### 3.4 (Tùy chọn) tiêm cả FFN? — **KHÔNG** ở v1.
MHSA là nơi prompt có nghĩa (key/value). FFN theo token độc lập nên prompt ở FFN vô ích. Bỏ qua.

### 3.5 Dual-bus gated no-share — công thức của hiện thực hiện tại

> Mục này cập nhật thiết kế đã được hiện thực sau spec ban đầu ở §3.1–3.4. Biến thể
> `dualbus_gated_noshare` dùng đồng thời history của pre/channel adapter và post/spatial adapter.
> `noshare` nghĩa là up-projection của prompt tách khỏi adapter; không có nghĩa mỗi layer có một
> up-projection riêng.

Ký hiệu:

- `a_j^pre, a_j^post ∈ R^(B×N×dp)`: bottleneck patch của pre/channel và post/spatial adapter tại layer `j`;
- `N=1000`, `dp=16`, `D=1024`, `M=5` với cấu hình 3DINO ViT-L hiện tại;
- tại layer `l`, cả hai nguồn context chỉ dùng history `j<l` để không tạo vòng phụ thuộc nhân quả.

#### A. Trộn history bằng DenseBus

Với `dense_mode=full`, hai bus tạo:

```text
d_l^pre  = Σ_(j<l) α_(l,j)^pre  a_j^pre
d_l^post = Σ_(j<l) α_(l,j)^post a_j^post

α_(l,j)^b = softmax_j(W_(l,j)^b),  b ∈ {pre, post}
```

Đây là chính `DenseBus` và ma trận `W` của hai adapter branch, không phải hai bus có tham số mới
trong prompt generator. Với `adjacent`, `d_l^b=a_(l-1)^b`. Ở layer 0 chưa có history:
`d_0^pre` fallback về current pre bottleneck `a_0^pre`, còn `d_0^post=0`.

#### B. Attention pooling độc lập trên hai bus

Mỗi nhánh dùng một learned attention pool riêng:

```text
s_(l,i)^b = w_b^T d_(l,i)^b + b_b
π_(l,i)^b = softmax_i(s_(l,i)^b)
c_l^b     = Σ_i π_(l,i)^b d_(l,i)^b ∈ R^(B×dp)
```

Hai pool `pre` và `post` tách tham số vì hai adapter có latent basis khác nhau. Mỗi pool được dùng
chung qua tất cả layer.

#### C. Scalar gate và gated concatenation

```text
g_l = sigmoid(G_l([c_l^pre ; c_l^post])) ∈ R^(B×1)

c_l^dual = [g_l c_l^pre ; (1-g_l)c_l^post] ∈ R^(B×2dp)
```

`G_l: Linear(2dp→1)` là riêng cho từng layer. Weight và bias của gate khởi tạo 0, do đó
`g_l=0.5` tại initialization. Hai context không cộng thành một vector `dp`; chúng được giữ ở hai
nửa riêng biệt để `W_gen[l]` học phép fuse tiếp theo.

#### D. Sinh M prompt token

```text
ΔP_l    = reshape(W_gen[l](c_l^dual)) ∈ R^(B×M×dp)
P_l^bot = P_base[l] + ΔP_l
P_l     = U_VPT(P_l^bot)             ∈ R^(B×M×D)
```

Trong đó:

- `W_gen[l]: Linear(2dp→M·dp)` và `P_base[l] ∈ R^(M×dp)` là riêng từng layer;
- `U_VPT: Linear(dp→D)` là một projection dùng chung qua các VPT layer;
- ở biến thể `noshare`, `U_VPT` là tham số riêng của VPT, không dùng chung với `adapter.up`.

Sơ đồ tối giản bên trong generator:

```text
pre history  -> pre DenseBus  -> pre AttnPool  -> c_pre  --\
                                                               -> scalar gate
post history -> post DenseBus -> post AttnPool -> c_post --/       |
                                                                    v
                                              [g*c_pre ; (1-g)*c_post]
                                                                    |
                                                        W_gen[l] + P_base[l]
                                                                    |
                                                   private shared U_VPT (dp->D)
                                                                    |
                                                         M prompt tokens P_l
```

#### E. Vị trí chèn prompt và đường tác động trong một block

Prompt được chèn **sau `Norm1`, trước MHSA**:

```text
x_hat_l = Norm1(x_l)
A_l^all = MHSA_l([P_l ; x_hat_l])
A_l     = A_l^all[:, M:, :]                 # bỏ output tại M vị trí prompt

u_l^pre = PreAdapter_l(x_hat_l)             # không nhận prompt
x'_l    = x_l + LayerScale1(A_l) + u_l^pre

x_hat'_l = Norm2(x'_l)
u_l^post = PostAdapter_l(x_hat'_l)           # chỉ thấy ảnh hưởng gián tiếp qua real tokens
x_(l+1)  = x'_l + LayerScale2(MLP(x_hat'_l)) + u_l^post
```

Vì vậy prompt token **không đi qua pre adapter, post adapter, MLP hay residual stream**. Nó chỉ tồn tại
trong một lần MHSA rồi bị bỏ. Tuy nhiên, thông qua attention, prompt làm thay đổi output CLS/patch token
thật; thay đổi này đi vào residual stream, nên post adapter cùng layer và cả hai adapter ở các layer sau
đều chịu ảnh hưởng **gián tiếp**.

#### F. Base-proxy metric loss cho context-VPT

Biến thể `dualbus_gated_shared_baseml` giữ prompt đầy đủ context-aware khi đưa vào MHSA:

```text
P_l(x) = U_shared(P_base[l] + delta_l(x))
```

nhưng chỉ dùng phần anchor tĩnh làm class proxy:

```text
Pbar_l = U_shared(P_base[l])
```

Với `M=5`, năm hàng của `P_base[l]` được gán cố định cho KL 0–4. Loss trên các layer sâu:

```text
L = L_cls
    + beta   L_ML(X_l, Pbar_l)
    + lambda L_ML(Pbar_l, CLS_l)
```

`delta_l(x)` bị loại khỏi phía proxy để danh tính lớp không thay đổi theo bệnh nhân. Nó vẫn có thể nhận
gradient ML gián tiếp qua feature sau MHSA. Run dùng `--ml_proxy base --ml_beta 0.05 --ml_lambda 0.05`;
raw+ML cũ tiếp tục dùng raw prompt làm proxy và không đổi hành vi.

---

## 4. Identity-at-init & tính đúng đắn
- Init `P_base=0`, `W_gen=0` → prompt = `up(0)=0` (vector 0).
- Prompt vector-0 vẫn "loãng" attention: key=0 → điểm attention của token thật tới prompt = 0 → mỗi prompt
  chiếm softmax-mass ∝ exp(0). Với M=5, N=1001 → ~M/(N+M) ≈ **0.5%** mass đổ vào prompt **value=0** → output ≈
  0.995× attention thật. **Nhiễu init ~0.5%, lành**, train thích nghi nhanh.
- **7 unit-test lõi + `assert_identity_at_init` vẫn PASS** vì `use_vpt=False` mặc định → nhánh VPT không chạy,
  forward y hệt hiện tại. (Nếu muốn identity bit-exact cả khi VPT bật: thêm gate `γ` init 0 nhân vào
  `(a_vpt − a_base)` — nhưng tốn 2× attention; xem §9, không khuyến nghị cho v1.)

---

## 5. Param & compute
- `P_base`: `L·M·dp` (24·5·16 ≈ 2K).
- `W_gen`: `L · ctx_dim·(M·dp)`; local/densebus ctx_dim=dp=16 → 24·16·80 ≈ 31K; both → ~61K.
- `vpt_pool` (nếu attn-pool học được): `L · dp` ≈ vài trăm.
- `up`: **tái dùng adapter.up → 0 param mới** (khuyến nghị) hoặc riêng `dp·D`·L ≈ 384K.
- **Tổng thêm ~35–65K param (~1.5–2.5% của adapter 2.6M).** Compute: attention trên N+M thay N (+0.5%).

---

## 6. Quyết định "tái dùng up-proj" (quan trọng)
- **Khuyến nghị:** truyền `self.pre.adapters[l].up` (hoặc 1 up dùng chung) làm `up_proj` cho `VptPromptGen`
  → prompt và adapter chia sẻ không gian nâng dp→D → đúng tinh thần "prompt sinh từ ConvPass" + rẻ nhất.
- Rủi ro: gradient prompt chảy vào `up` của adapter (đang cũng train) → có thể nhiễu. Nếu muốn tách sạch để
  đọc đóng góp riêng, dùng `up` riêng (thêm ~384K param). **Đề xuất chạy cả 2 như 1 ablation phụ** (`--vpt_share_up`).

---

## 7. Flags & config (tất cả default = hành vi cũ)

`run_config.py::RunConfig` thêm:
```python
use_vpt: bool = False          # bật CA-VPT
vpt_len: int = 5               # M prompt-token / layer
vpt_ctx: str = "densebus"      # {"densebus","local","both"}
vpt_share_up: bool = True      # dùng chung up-proj của adapter (False = up riêng)
vpt_pool: str = "attn"         # {"attn","mean"} cách pool context trên n_patch
```
`train.py` thêm arg tương ứng (`--use_vpt` store_true, `--vpt_len`, `--vpt_ctx`, `--vpt_share_up` /
`--no_vpt_share_up`, `--vpt_pool`) và gán vào run_cfg (giống pattern các flag Tier-1 đã có).

`EvikoConvModel.__init__`: nhận các tham số VPT; nếu `use_vpt` thì khởi tạo `self.vpt_gen`, `self.vpt_pool`,
lưu `self.M`, `self.vpt_ctx`. Yêu cầu `use_adapter=True` (VPT dựa vào bottleneck ConvPass) → assert hoặc
fallback local-context-tự-tính nếu ai đó bật VPT mà `--no_adapter` (đề xuất: **assert `use_adapter` khi `use_vpt`**).

`meta.json` (train.py): thêm các field VPT để `viz.py`/`factory` dựng lại đúng model khi eval.

---

## 8. Ràng buộc & nơi ĐƯỢC/KHÔNG được sửa
- **KHÔNG sửa** lõi toán: `config.py` (chỉ THÊM field, không đổi field cũ), `adapters.py`, `dense.py`
  **phần math** + 7 test trong `tests/test_dense.py`. `DenseBus.mix_in` được **gọi lại** (public API) chứ không sửa.
- **ĐƯỢC sửa:** `model.py` (forward + __init__, thêm nhánh `if self.use_vpt`), `run_config.py` (thêm field),
  `train.py` (thêm arg + meta), tạo mới `vpt.py` (module `VptPromptGen`, `AttnPool`). Có thể cần
  `factory.py`/`viz.py` đọc field VPT mới từ meta.
- **Bắt buộc:** chạy `python -m eviko_conv.tests.test_dense` sau khi sửa → **7/7 PASS** (VPT off không đổi gì).
- **Resume-compatible:** VptPromptGen là `nn.Module` bình thường → tự nằm trong `state_dict`/`optimizer` →
  cơ chế `last.pt`/`--resume` (đã có, xem live-results §⚙️) hoạt động không cần sửa.

---

## 9. Knob còn để ngỏ (Fable/bạn chốt khi tune)
1. **M (vpt_len):** thử {2, 5, 10}. M lớn → biểu đạt mạnh hơn nhưng loãng attention nhiều hơn ở init.
2. **vpt_pool:** `attn` (pooling học được) vs `mean`. attn linh hoạt hơn, mean rẻ & ổn định.
3. **W_gen per-layer vs chia sẻ:** per-layer (spec hiện tại) tốn hơn nhưng biểu đạt theo độ sâu; nếu overfit → chia sẻ 1 W_gen.
4. **share_up:** True (rẻ, gắn ConvPass) vs False (tách sạch, đọc đóng góp riêng).
5. **Gate identity bit-exact** (γ init 0 trên `a_vpt−a_base`): chỉ thêm nếu thấy init nhiễu 0.5% gây bất ổn (khó xảy ra).
6. **Prompt cho pre-attn của tất cả layer** vs chỉ `deep_half` (dùng lại `_adapter_active`). Đề xuất: theo `_adapter_active`.

---

## 10. Ma trận thí nghiệm đề xuất (so sánh 3 biến thể + cô lập đóng góp)
Chạy trên 3DINO ViT-L, baseline = cấu hình `full/weighted_sum/dp16` (= `s2_dense_3dino`). Mỗi run = baseline + đúng 1 thay đổi.

| Run | Flag thêm | Trả lời câu hỏi |
|---|---|---|
| `s3c_vpt_local`    | `--use_vpt --vpt_ctx local`    | VPT context từ layer hiện tại có thêm gì trên ConvPass? |
| `s3c_vpt_densebus` | `--use_vpt --vpt_ctx densebus` | ⭐ prompt điều kiện hoá bởi DenseBus (story chính) |
| `s3c_vpt_both`     | `--use_vpt --vpt_ctx both`     | gộp 2 nguồn có tốt hơn? |
| `s3c_vpt_static`   | `--use_vpt --vpt_ctx local` + W_gen đóng băng 0 | **ablation quan trọng:** VPT TĨNH (như VPT gốc) — để đo phần "context-aware" đóng góp thêm bao nhiêu so với prompt tĩnh |
| (đối chứng) `s2_dense_3dino` | — (đã có) | baseline không VPT |

**Đọc kết quả:** so QWK/acc từng run với `s2_dense_3dino`. `static` vs `local/densebus` = **giá trị của tính
context-aware**. `densebus > local` = DenseBus cung cấp context tốt hơn context cục bộ (củng cố đóng góp bus).
Mỗi run xuất `dense_W_*.png` như cũ + (đề xuất mới) heatmap độ lớn `‖delta prompt‖` theo layer để diễn giải.

> **Chi phí:** mỗi run ~ như 1 run Stage-3 (ViT-L, 30 epoch). Xếp SAU hàng đợi Stage-3 hiện tại (dùng cùng
> launcher `par_stage3.sh` — thêm tên vào mảng NAMES + FLAGS), resume-safe, không đụng 3 run đang chạy.

---

## 11. Kế hoạch test trước khi tin
1. `python -m eviko_conv.tests.test_dense` → **7/7 PASS** (VPT off).
2. `assert_identity_at_init` với `use_vpt=False` → PASS (max|Δ|<1e-5).
3. Smoke resume-style (như đã làm cho `--resume`): data tí hon, vit_small, `--use_vpt --vpt_ctx densebus`,
   1–2 epoch → chạy được, shape khớp, loss giảm; kill giữa chừng → `--resume` tiếp đúng (VptPromptGen nằm trong last.pt).
4. In `count_trainable()` xác nhận param tăng đúng cỡ (~35–65K) so với baseline.

---

## 12. Tóm tắt cho Fable (checklist)
- [ ] `vpt.py`: `VptPromptGen` (§3.1), `AttnPool` (pool context, §3.2).
- [ ] `run_config.py`: thêm 5 field VPT (§7), **không đổi field cũ**.
- [ ] `model.py::__init__`: khởi tạo VPT khi `use_vpt` (assert `use_adapter`); truyền `up` theo `vpt_share_up`.
- [ ] `model.py::forward`: nhánh tiêm prompt (§3.2) — chỉ khi `use_vpt and active`; VPT off → forward y cũ.
- [ ] `train.py`: args + ghi field VPT vào `meta.json`.
- [ ] `factory.py`/`viz.py`: đọc field VPT mới (nếu cần dựng lại model để eval/visualize).
- [ ] Chạy 4 test ở §11. 7/7 test_dense phải xanh.
- [ ] (khi chạy) thêm `s3c_vpt_*` vào `par_stage3.sh` NAMES/FLAGS, resume-safe.

*(Tài liệu này do phiên trước soạn để bàn giao. Nếu implement xong, cập nhật [EVIKO_V4_LIVE_RESULTS.md](EVIKO_V4_LIVE_RESULTS.md)
§2 (đã sửa gì) + §3 (bảng kết quả `s3c_vpt_*`) + §4 (nhận xét: context-aware có thắng prompt tĩnh không).)*

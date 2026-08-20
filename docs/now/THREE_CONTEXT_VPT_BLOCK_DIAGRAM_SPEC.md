# Specification để vẽ hai pipeline Context VPT

> Mục tiêu của file này là mô tả từng **khối** theo thứ tự để vẽ hình kiến trúc.
> Mỗi Linear, dot product, scale, Softmax, Tanh/Sigmoid, nhân phần tử và phép
> cộng quan trọng đều là một block riêng. Không dùng base prompt qua `up`.

Quy ước: dấu `*` giữa scalar/tensor đã broadcast hoặc hai tensor cùng shape là
phép nhân phần tử. Dot product chỉ dùng trong các block attention, như `Q K^T`
hoặc `A V`.

## 0. Quy ước chung cho cả hai pipeline

| Ký hiệu | Shape | Vai trò |
|---|---:|---|
| `B_l` | `M × D` | semantic base prompts riêng của layer `l`; persistent qua epoch, trực tiếp ở backbone embedding space |
| `H_pre,l` | `N × dp` | patch bottleneck tokens từ pre/channel bus, causal và có sẵn trước MHSA |
| `c_l` | `M × r` | patient context riêng cho M prompts, với `r` thường chọn bằng `dp` ở bản nhẹ |
| `d_l` | `M × r` | candidate correction latent |
| `U_delta` | `r → D` | **up-projection chỉ dành cho correction**; base `B_l` không đi qua đây |
| `Delta_l` | `M × D` | correction sau `U_delta` |
| `P_l` | `M × D` | prompt thật được concat vào MHSA |

Vị trí của up luôn là:

$$
d_l\ \xrightarrow{\;U_\Delta\;}\ \Delta_l
\ \xrightarrow{\text{optional gate}}\ \text{cộng với }B_l.
$$

Không có đường `B_l → U_delta`. Nếu sau này so share/no-share, đó chỉ là quyết
định `U_delta` có tie với pre-adapter up hay là bản copy private; vị trí của nó
trong hình không đổi.

## 1. Block chung: Prompt-wise cross-attention

Đây là phần giống nhau ở cả hai pipeline. Vẽ thành các block sau, không gom tất
cả thành một hộp “attention” nếu cần minh họa cơ chế.

```text
B_l ───────────────→ [LayerNorm] → [Linear W_Q] ──────────────→ Q        (M × r)

H_pre,l ───────────→ [LayerNorm] → [Linear W_K] ──────────────→ K        (N × r)
H_pre,l ───────────→ [LayerNorm] → [Linear W_V] ──────────────→ V        (N × r)

Q, K ──────────────→ [Dot product: Q K^T] ────────────────────→ scores   (M × N)
scores ────────────→ [Scale: / sqrt(r)] ───────────────────────→ scaled scores
scaled scores ─────→ [Softmax over N patch tokens] ────────────→ A        (M × N)
A, V ──────────────→ [Dot product: A V] ───────────────────────→ c_l     (M × r)
```

Mỗi hàng của `A` là attention map riêng cho một base prompt. Đây là lý do cần
vẽ `Q` từ `B_l`, không dùng một learned query hoặc one-vector attention pool.

## 2. Pipeline A — residual context VPT

Pipeline này là control tối giản: không có gate; mỗi layer xử lý độc lập.

```text
H_pre,l + B_l
  → [Prompt-wise cross-attention, Section 1]
  → c_l
  → [Linear W_d: r → r]
  → [Optional Tanh]
  → d_l
  → [Linear U_delta: r → D]                 ← đây là UP
  → Delta_l

theta_rho_l
  → [Trainable scalar, one per layer]
  → [rho_max · Sigmoid]
  → rho_l                                  (one scalar for layer l)

rho_l, Delta_l
  → [Scalar multiply]
  → scaled_delta_l = rho_l · Delta_l

B_l, scaled_delta_l
  → [Add]
  → P_l = B_l + scaled_delta_l
  → [Concat P_l with real tokens]
  → MHSA
```

Trong hình, `B_l` cần tách thành hai nhánh: một nhánh đi vào `W_Q` của
cross-attention, nhánh còn lại đi thẳng vào block `[Add]` cuối. `U_delta` đặt
ngay sau Tanh/candidate latent, trước block `[Scalar multiply]`. `theta_rho_l`
không nhận context và không sinh theo bệnh nhân: optimizer học nó qua các
forward, còn trong mỗi forward nó là một scalar dùng chung cho mọi prompt của
layer `l`.

## 3. Pipeline B — GRU-inspired gated candidate, không memory

Đây là pipeline ưu tiên. Nó giữ reset/update logic của GRU nhưng không vẽ
đường state sang layer sau.

### 3.1 Project base về latent correction space

```text
B_l
  → [LayerNorm]
  → [Linear W_B: D → r]
  → b_l                                      (M × r)
```

Song song, tạo `c_l` bằng prompt-wise cross-attention của Section 1.

### 3.2 Reset gate và candidate correction

```text
b_l, c_l
  → [Concat]
  → [Linear W_r: 2r → r]
  → [Sigmoid]
  → r_l                                      (M × r)

r_l, b_l
  → [Element-wise multiply *]
  → r_l * b_l

(r_l * b_l), c_l
  → [Concat]
  → [Linear W_d: 2r → r]
  → [Tanh]
  → d_l                                      (M × r)
```

### 3.3 Update gate và prompt output

```text
b_l, c_l
  → [Concat]
  → [Linear W_z: 2r → 1]                    ← scalar gate mỗi prompt ở bản đầu
  → [Sigmoid]
  → z_l                                      (M × 1)

d_l
  → [Linear U_delta: r → D]                 ← đây là UP
  → Delta_l                                 (M × D)

z_l
  → [Broadcast to D]
  → z_l^(D) = repeat_D(z_l)                 (M × D)

z_l^(D), Delta_l
  → [Element-wise multiply *]
  → gated_delta

B_l, gated_delta
  → [Add]
  → P_l = B_l + z_l * Delta_l
  → [Concat P_l with real tokens]
  → MHSA
```

Ở đây `z_l` có shape `(M × 1)` và `Delta_l` có shape `(M × D)`. Broadcast chỉ
lặp scalar của prompt `m` qua cả `D` channel; phép tính là
`gated_delta[l,m,d] = z[l,m] * Delta[l,m,d]`, không phải dot product. Dot
product sẽ làm mất vector delta D-dimensional và không đúng với pipeline này.

Nếu thử group gate, chỉ thay block `[Linear W_z: 2r → 1]` thành
`[Linear W_z: 2r → G]`, ví dụ `G=8`, rồi thêm block `[Broadcast each group to
D/G channels]`. Không cần full D-vector gate trong hình khởi đầu.

### 3.4 Mức độ giống GRU

Trong block này, “thông tin cũ” là semantic base của layer hiện tại:
`B_l` ở D-space, hoặc `b_l = W_B(LN(B_l))` ở latent space. “Thông tin mới” là
context `c_l` lấy từ patch bus của bệnh nhân và candidate correction `Delta_l`
được sinh từ context đó.

- Reset gate `r_l` chỉ điều tiết lượng `b_l` đi vào candidate branch:
  `d_l = Tanh(W_d([r_l * b_l ; c_l]))`. Khi `r_l` nhỏ, candidate ít dùng
  semantic base trực tiếp hơn. Nó **không** xóa `B_l` khỏi prompt output; nhánh
  cộng cuối vẫn bắt đầu từ `B_l`.
- Update gate `z_l` broadcast theo D rồi nhân với `Delta_l`. Khi `z_l` nhỏ,
  prompt gần base; khi `z_l` lớn, prompt nhận nhiều patient-specific correction.
  Nếu đặt candidate đầy đủ là `P_tilde_l = B_l + Delta_l`, công thức hiện tại
  tương đương:

  ```text
  P_l = B_l + z_l * Delta_l
      = (1 - z_l) * B_l + z_l * P_tilde_l
  ```

  Vì vậy vai trò update gate khá gần GRU chuẩn, dù được viết dưới dạng residual.

Đây vẫn **không phải GRU cell đầy đủ**: không có hidden state `h_(l-1)`, không
có state truyền sang layer kế tiếp, và `B_l` của layer sau không phải output của
layer trước. Vì thế tên chính xác là **GRU-inspired gated residual prompt
updater** hoặc **single-layer GRU-style update**, không nên gọi ngắn gọn là GRU.

## 4. Optional: cách vẽ post/spatial fusion nếu run fusion được giữ

Không cho post bus đi thẳng vào concat với pre bus. Vẽ một nhánh riêng trước
cross-attention/candidate:

```text
H_pre,l  → [LN + projector phi_pre]  → c_pre,l,m
H_post,<l → [LN + projector phi_post] → c_post,l,m

c_pre,l,m, c_post,l,m, b_l
  → [Concat]
  → [Linear]
  → [Sigmoid]
  → eta_l,m                                 (scalar hoặc group gate)

eta_l,m, c_post,l,m
  → [Element-wise multiply]
  → eta_l,m * c_post,l,m

c_pre,l,m, (eta_l,m * c_post,l,m)
  → [Add]
  → c_l,m
```

Sau đó `c_l,m` đi vào Pipeline A hoặc B. Gate `eta` nên init nhỏ để hình
mặc định là pre-only; post chỉ là residual evidence delayed.

## 5. Những nhãn cần ghi trực tiếp trên hình

1. `B_l: layer-specific semantic base; DA-VPT ML proxy`.
2. `H_pre,l: causal channel-bus patch tokens`.
3. `U_delta: correction decoder only — base bypasses it`.
4. Với Pipeline A: `theta_rho_l -> rho_l`, một scalar trainable riêng của layer,
   rồi `[Scalar multiply]` với `Delta_l`.
5. Với Pipeline B: `r = semantic compatibility gate`,
   `z = patient adaptation magnitude gate`.
6. `Prompt output discarded after MHSA`.

## 6. Tanh và scale: điều gì là bắt buộc?

`Tanh` là hàm hyperbolic tangent:

$$
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}},\qquad -1<\tanh(x)<1.
$$

Nó gần tuyến tính quanh 0 nhưng bão hòa khi trị tuyệt đối của input lớn. Trong
GRU, `Tanh` là activation chuẩn để tạo candidate bị chặn; điều này giúp biên độ
update ổn định.

Trong **GRU-inspired gated candidate**, `Tanh` ở block candidate là hợp lý:

```text
[Linear candidate] → [Tanh] → h_tilde
```

Trong **residual không memory**, `Tanh` không bắt buộc. Nó chỉ là một lựa chọn
để giới hạn candidate delta. Baseline residual sạch hơn có thể dùng:

```text
[Linear hoặc LayerNorm + Linear] → d → [U_delta] → [Learnable per-layer rho_l] → Add
```

Nếu dùng `Tanh` trong residual, đó là ablation về bounded correction, không phải
định nghĩa của residual. Vì `Tanh` saturation có thể làm gradient nhỏ, không
nên mặc định xem nó luôn tốt hơn linear.

Trong **Pipeline A residual không gate**, `rho_l` được chốt là một scalar dương
học được riêng cho từng layer. Nó shared qua mọi prompt và bệnh nhân của layer
đó; nó không phải gate đo specialness của từng bệnh nhân. Vẽ block
`[Positive learnable per-layer scale rho_l]` ở Pipeline A:

```text
theta_rho_l (trainable, initialized for rho_l ≈ .02-.05)
  → [Sigmoid or Softplus parameterization]
  → rho_l > 0
```

Trong hình, block này đặt **sau `U_delta` và trước `[Add]`**. `rho_l` là một
scalar cho layer `l`, shared qua mọi prompt/bệnh nhân; `U_delta` của residual
control là frozen copy ban đầu. Chỉ `theta_rho_l`, context extractor và
candidate generator được học ở Run 1–2.

Sau đó gradient từ prompt output đi qua `rho_l` như mọi parameter khác. Dùng
`rho_l = rho_max * sigmoid(theta_rho_l)` nếu muốn có trần rõ ràng; `Softplus` đơn
thuần không có trần và có thể tăng quá mức. Các pipeline có gate/update riêng
không cần thêm `rho_l`:

- `z_l,m` hoặc `g_l,m`: hệ số học được, phụ thuộc prompt và patient, đo mức
  adaptation riêng.

Task loss luôn có thể truyền gradient về `rho_l` trong Pipeline A qua prompt thực
tế. ML loss chỉ truyền về `rho_l` nếu ML sample path dùng prompt đã có correction;
nếu proxy chỉ dùng base `B_l` tĩnh thì ML vẫn chỉ guide base, đúng với vai trò
semantic anchor.

Với residual `P_l = B_l + rho_l * U_delta(d_l)`, gradient được truyền theo đường
`loss -> P_l -> rho_l`. Một scalar `rho_l` nhận tổng đóng góp của mọi phần tử
prompt trong layer đó. Không khởi tạo rho đúng bằng 0 nếu `U_delta` cũng trainable,
vì khi đó nhánh delta có thể nhận gradient bằng 0. Nếu muốn kiểm tra decoder
trainable, freeze `rho_l` về giá trị của winner trước đó để tránh scale ambiguity.

Có một cảnh báo quan trọng: nếu `rho_l` và `U_delta` đều trainable thì scale không
identifiable. Với một hằng số dương `a`, `rho_l U_delta` và
`(a rho_l)(U_delta/a)` cho cùng output. Vì vậy nên chọn một trong các control:

1. Pipeline A: `U_delta` frozen copy + `rho_l` learnable — rõ nhất để đo layer
   adaptation;
2. nếu mở `U_delta` trong Pipeline A, freeze `rho_l` hoặc normalize decoder;
3. Pipeline B có gate/GRU-inspired update làm scale duy nhất, không thêm rho.

Không nên để đồng thời `rho_l`, gate per-prompt và `U_delta` tự do ngay run đầu;
chúng có thể học cùng một việc. Vì vậy chỉ Pipeline A residual không gate vẽ
`rho_l`; Pipeline B giữ đúng các block GRU-inspired gate ban đầu.

# EViKO / KOA-MRI — master plan tích hợp ViaPT vào Context-aware VPT

> Cập nhật: **2026-08-28**
>
> Đây là bản hợp nhất kế hoạch nghiên cứu sau khi đối chiếu DA-VPT, ViaPT,
> pipeline `eviko_conv` và các artifact Phase 1/2 hiện có. File này là working
> plan cho các run ViaPT/context tiếp theo; các tài liệu cũ vẫn được giữ làm
> provenance và lịch sử, không bị xóa hay sửa ngược.

## 0. Câu hỏi nghiên cứu

Pipeline cần trả lời bốn câu hỏi riêng, không gộp tất cả thành một claim:

1. **Instance awareness:** prompt phụ thuộc từng volume MRI có tốt hơn prompt
   tĩnh không?
2. **Cross-layer propagation:** giữ một phần thông tin prompt từ layer trước có
   tốt hơn việc tạo prompt độc lập ở mỗi layer không?
3. **Context source:** image token ban đầu `E0`, local/DenseBus context, hay sự
   kết hợp của chúng là nguồn tín hiệu phù hợp nhất?
4. **Semantic guidance:** DA-VPT có giúp prompt học semantic ổn định không,
   và nó còn có ích sau khi prompt đã có nhánh instance-aware không?

Không được trả lời bốn câu hỏi này bằng một run đồng thời thay đổi backbone,
DenseBus, generator, loss và training schedule.

## 1. Anchor dự án và bất biến thực nghiệm

### 1.1 Bài toán

EViKO phân loại một volume 3D knee MRI DESS thành năm grade KL `0, 1, 2, 3,
4`. Dataset hungph đã được kiểm tra có split:

```text
train 5,698 | validation 815 | test 1,636
```

Phân bố train xấp xỉ `KL0 39.75%`, `KL1 18.18%`, `KL2 26.22%`, `KL3 12.92%`,
`KL4 2.93%`. Với physical batch 8, khoảng `78.8%` batch không có KL4 và chỉ
khoảng `7.7%` batch có đủ cả năm grade. `ml_pool=tokens` chỉ lặp label volume
trên nhiều patch, không tạo thêm bệnh nhân hay positive class mới.

### 1.2 Backbone và trainable scope

Anchor hiện hành để so sánh là native 3DINO ViT-L/24 hoặc control ViT tương
ứng, frozen backbone, trainable adapter/DenseBus, prompt/generator và head.
DenseNet121 vẫn là baseline khoa học bắt buộc vì đang mạnh hơn nhiều entry
ViT/PEFT trong live table. Không được diễn giải một kết quả ViT tốt là “ViT
luôn hơn CNN”.

Các run phải ghi riêng số parameter trainable. Native 3DINO có `D=1024`, depth
24; ViT-B control có dimension khác và không được trộn checkpoint hay prompt
shape giữa hai backbone.

### 1.3 Protocol mặc định

Trừ khi một ablation nói rõ khác đi, giữ nguyên:

```text
physical train batch 8, eval batch 4, không gradient accumulation
BF16 AMP, train workers 8, eval workers 4, seed 42
30 epochs, patience 10, Adam lr=1e-4, weight_decay=0
OneCycleLR: max_lr=3e-4, pct_start=.2, div_factor=10, final_div_factor=1000
gradient clip 1, focal gamma 1.2
```

Checkpoint được chọn bằng validation rule đã khai báo trước; test chỉ chạy một
lần sau khi checkpoint đã cố định. Không chọn kiến trúc hoặc checkpoint bằng
test metric rồi gọi đó là kết quả confirmatory.

### 1.4 Qualification trước khi mở architecture queue

Mỗi candidate tương lai cần evidence bundle và qualification theo
`REPRODUCIBILITY_QUALIFICATION_PROTOCOL_20260820.md`. Tối thiểu phải xác nhận
source/config/data/pretrained hash, command đầy đủ, model state, batch trace và
checkpoint semantics. Các kết quả hiện tại vẫn chủ yếu là one-seed exploratory.

Artifact cũ phải được đọc qua `meta.json`, `command.txt`, log và output marker.
G1 context đã có artifact hoàn tất; G2/G3 chỉ có artifact/meta hoặc log một
phần; G4 chưa có completed artifact ở snapshot này. Không báo G2/G3/G4 là
winner và không tự ý resume hay launch thay thế.

## 2. Ba lớp quyết định

Trong file này, ba loại thay đổi được tách như sau:

| Loại | Ví dụ | Cách so sánh |
|---|---|---|
| **Kiến trúc** | E0 generator, PCA propagation, DenseBus memory, cross-attention | Giữ loss, data, backbone và schedule cố định |
| **Training overlay** | two-phase, no DA, DA trên base, DA warm-start | Chỉ áp lên architecture đã chọn và có control |
| **Diagnostic/control** | detach ML, stop-gradient, fixed decoder, novelty score | Dùng để giải thích cơ chế, không tự gọi là model mới |

`E1`, `F1`, `F2`, `F3` bên dưới chủ yếu là training overlay, không phải bốn
kiến trúc độc lập.

### 2.1 Hai research family phải giữ riêng

Có hai cách sử dụng kế hoạch này:

1. **ViaPT-only:** chạy `C1–C6` với `F1 no-DA`. Mục tiêu là đo instance
   generator, PCA propagation và memory mà không có Proxy-Anchor/DA-VPT. Đây là
   family bắt buộc để biết ViaPT tự nó có ích cho MRI hay không.
2. **DA-VPT + ViaPT:** giữ semantic base `B_l` làm đối tượng DA-VPT, sau đó thêm
   delta/memory của ViaPT. Các overlay `F2` và `F3` thuộc family này. Delta và
   instance prompt không được dùng làm class proxy.

Vì vậy câu trả lời là **đúng, kế hoạch có cả phiên bản chỉ ViaPT và phiên bản
ghép DA-VPT + ViaPT**. C5 là kiến trúc chung; `F1/F2/F3` quyết định có bật DA-VPT
hay không.

## 3. ViaPT gốc và khác biệt với pipeline hiện tại

### 3.1 ViaPT gốc

ViaPT có hai module độc lập nhưng phối hợp được:

```text
image tokens E0
      │
      ▼
instance generator G ──► (mu, sigma) ──► instance prompts
      │
      └── KL regularization về N(0, I)

prompt output layer l-1 Z_(l-1)
      │
      ▼
PCA giữ m chiều quan trọng ── concat ── learnable tail D-m chiều
      │
      ▼
prompt input layer l
```

Ở layer đầu, tổng số prompt `p` được chia thành một phần instance-aware và một
phần dataset-level. Generator trong paper nhận **image token `E0`**, không nhận
DenseBus sau adapter. Với mỗi volume:

```text
(mu, sigma) = G(E0)
z_i ~ N(0, I)
p_inst_i = z_i * sigma + mu
```

Với layer sau, nếu `Z_(l-1)` có shape `(p, D)`:

```text
Z_pca_(l-1) = Phi_m(Z_(l-1))       # (p, m)
P_new_(l-1) = learnable parameters # (p, D-m)
P_combined  = concat(Z_pca, P_new) # (p, D)
```

`m=0` tương đương VPT-Deep; `m=D` tương đương VPT-Shallow. `0<m<D` là phổ
liên tục giữa hai cực này. Con số `m≈128` trong paper là evidence trên benchmark
của paper, không phải giá trị mặc định đã được chứng minh cho MRI/3DINO.

Paper gốc train end-to-end với CE + KL. “Phase 1 static/hard prompt rồi Phase 2
mở generator” là training variant của kế hoạch dự án, không được ghi là exact
protocol của paper.

#### Phạm vi hoạt động của Gaussian generator

Với **ViaPT faithful**, generator Gaussian chỉ chạy **một lần ở layer đầu**:

```text
E0 ──► G ──► (mu, sigma) ──► sample/fixed instance prompts I_0
                              │
                         Z_0 = [I_0 ; P_dom,0]
```

Ở các layer sau, không gọi lại `G`, không đưa `E0` trực tiếp vào generator và
không sinh lại instance prompt từ image token. Thay vào đó:

```text
Z_(l-1) ──► Phi_m / PCA ── concat ── learnable tail ──► P_l
                                                  │
                                                  ▼
                                              MHSA ──► Z_l
```

Như vậy ảnh hưởng của Gaussian generator vẫn tồn tại ở layer sau, nhưng chỉ
**gián tiếp** thông qua các principal components được giữ lại từ `Z_(l-1)`.
Nếu `m=0`, instance information từ layer trước bị loại hoàn toàn; nếu `m>0`,
một phần được truyền tiếp; nếu `m=D`, toàn bộ prompt output được truyền.

Quy tắc này áp dụng cho C1 và C3 khi dùng Gaussian generator đúng tinh thần
paper. C2 cố ý không có generator để đo riêng PCA propagation. Ngược lại, C4,
C5 và C6 là hybrid của dự án: C4 sinh DenseBus tail ở các layer, C5 condition
generator hiện tại ở các layer, còn C6 có global `G(E0)` một lần nhưng vẫn có
local DenseBus delta theo layer. Ba graph này không được gọi là exact ViaPT
generator protocol.

#### Cấu hình generator được paper xác nhận và phần còn mơ hồ

Paper xác nhận ở §3.2 rằng instance generator là một **learnable 2-layer
convolutional encoder** nhận `E0`. Tuy nhiên PDF không ghi đủ các chi tiết để
reproduce layer-by-layer: không có kernel size, stride, padding, số hidden
channels, activation, normalization hay pooling cụ thể. Appendix D lại mô tả
implementation là **lightweight MLP encoder**. Vì vậy hai điều sau phải tách
riêng:

```text
[FACT] g: R^(k×d) -> R^(2×d), output (mu, sigma), mu/sigma ∈ R^d
[FACT] reparameterization: p_inst_i = z_i * sigma + mu, z_i ~ N(0, I)
[FACT] deterministic ablation có thể đổi output thành R^(lambda×d)
[UNKNOWN] cấu hình Conv/MLP cụ thể của tác giả
```

Không được ghi `Conv1d(kernel=...)` hay `MLP(hidden=...)` của dự án là cấu hình
paper nếu chưa có source code/supplement bổ sung.

**Cấu hình control cho một implementation 3DINO có thể audit** (đây là project
choice, không phải paper fact): vì EViKO biết patch grid thật là `10×10×10`,
generator Conv3d có thể reshape token về lưới 3D để giữ lân cận không gian:

```text
E0:                                      (B, N=1000, D)
reshape patch grid:                      (B, D, 10, 10, 10)
depthwise Conv3d(D, D, kernel=3,        -> GELU
                 padding=1, groups=D)
pointwise Conv3d(D, 2D, kernel=1)       -> [aggregation về một vector]
split 2D                                -> mu, raw_sigma
sigma = softplus(raw_sigma) + eps
```

Với native 3DINO, `D=1024`; với ViT-B, thay theo dimension backbone. Đây là
2-layer convolutional encoder dạng depthwise-separable: layer đầu trộn lân cận
3D nhưng không làm nổ số parameter, layer sau trộn channels và tạo `2D`. Một
aggregation như global average pool là **lựa chọn triển khai của ta**, không phải
chi tiết paper đã xác nhận; paper chỉ yêu cầu generator cuối cùng tạo một cặp
`(mu, sigma)` cho mỗi volume.

Average pool không nên được coi là main choice cho MRI. Nó chỉ là control có
ba ưu điểm: không thêm tham số, ổn định và tạo global summary đơn giản. Đổi
lại, nó đối xử gần như đồng đều với toàn bộ patch và có thể làm loãng một tổn
thương nhỏ hoặc signal KL cục bộ. Vì vậy queue nên đặt:

```text
control: G-Conv3d + global average pool
main candidate: G-Conv3d + learned attention/gated pooling
ablation: mean+max pooling hoặc MLP-only
```

Attention/gated pooling cần có một query hoặc spatial gate học từ feature volume
để chọn vùng có ích, nhưng phải log attention entropy và kiểm tra collapse. Không
được gộp thay đổi pooling này với thay đổi generator layer count hoặc PCA trong
cùng một ablation.

Tuy nhiên, `mu` và `sigma` không phải một bản đồ bệnh học 3D. Chúng là hai vector
toàn volume mô tả phân phối của prompt latent, nên generator không bắt buộc phải
giữ đầy đủ topology 3D. Vì vậy `Conv1d` cũng là một lựa chọn hợp lệ:

```text
E0: (B, N, D) -> transpose (B, D, N)
Conv1d(D, Cg, kernel=1) -> GELU
Conv1d(Cg, 2D, kernel=1)
mean-pool theo N -> mu, raw_sigma
```

Với `kernel=1`, Conv1d chỉ chiếu từng token rồi aggregate; nó không giả định
hai token kề nhau trong thứ tự flatten là hai patch kề nhau trong không gian.
Nếu dùng `kernel>1`, Conv1d bắt đầu đưa vào prior về token order. Prior đó có
thể hữu ích nhưng với lưới `10×10×10` phải xem là ablation, vì ranh giới của
thứ tự flatten không phản ánh lân cận 3D đầy đủ.

Do đó thứ tự diễn giải nên là:

```text
Conv1d(k=1)       = baseline global token encoder, ít giả định
Conv3d            = thêm spatial 3D inductive bias
Conv1d(k>1)       = thêm token-order inductive bias
```

Nếu generator chỉ cần global prompt statistics, `Conv1d(k=1)` hoặc MLP sau
summary có thể đủ và rẻ hơn Conv3d. Conv3d đáng thử khi muốn kiểm tra giả thuyết
rằng local spatial aggregation giúp bắt lesion signal hiếm mà global summary
đơn giản làm mất.

MLP là một lựa chọn hoàn toàn hợp lệ, thậm chí gần với Appendix D hơn:

```text
E0 (B, N, D) -> aggregation/token summary -> (B, D)
             -> Linear(D, D/4) -> GELU
             -> Linear(D/4, 2D)
             -> split mu, raw_sigma
```

Paper có mâu thuẫn giữa “2-layer convolutional encoder” ở §3.2 và “lightweight
MLP encoder” ở Appendix D. Vì vậy nên coi `MLP`, `Conv3d + aggregation` và
`Conv1d trên token order` là ba generator ablation riêng. Không gộp aggregation
được chọn trong implementation của ta vào claim về cấu hình tác giả.

**Kết quả audit toàn bộ `ViaPT.pdf` (2026-08-28):** không tìm thấy thêm mô tả
generator ở Appendix A, B hoặc C. Appendix D chỉ bổ sung backbone ViT-B/16
(`12` layers, `D=768`, `196` patches), PCA `m=128`, training configuration và
nhắc lại “lightweight MLP encoder followed by reparameterization sampling”.
Table 16 chỉ so sánh deterministic generator output `lambda × D` với latent
sampling, không mô tả internal layers. Figure 2 cũng chỉ vẽ block “Encoder”.

Vì vậy paper **không xác nhận** kernel size, stride, padding, số channels,
activation, normalization, pooling hoặc việc có MLP head sau Conv hay không.
Mọi cấu hình cụ thể trong project phải được ghi là implementation choice/ablation;
không được gọi là reproduction exact của ViaPT generator.

### 3.2 Pipeline context hiện tại

Graph hiện tại về bản chất là:

```text
DenseBus H_l ──► pool/context_l ──► generator_l ──► delta_l
                                                     │
static base B_l ─────────────────────────────────────┴─► prompt P_l
                                                          │
                                                          ▼
                                                       MHSA
                                                          │
                                  prompt output sau MHSA bị discard
```

Mỗi layer có `B_l`/generator riêng. Không có `Z_(l-1)` được truyền sang layer
sau, nên generator hiện tại không có memory thực. `B_l` và `B_(l+1)` cũng là hai
bộ prompt base độc lập, thường sống ở hai semantic coordinate khác nhau. Vì vậy
Lite-GRU hiện tại chỉ là **GRU-inspired gated residual theo layer**, không phải
GRU cell có hidden state xuyên layer.

### 3.3 Tác động của việc đổi nguồn context

| Nguồn | Tín hiệu mạnh | Rủi ro chính | Dự đoán |
|---|---|---|---|
| `E0` image token | thông tin volume đầy đủ, chưa bị bottleneck `dp=16` | ít task-aware, có background/noise, cùng là tín hiệu trước backbone | ổn định cho global patient state, nhưng có thể kém nhạy với feature bệnh học đã được adapter lọc |
| DenseBus `H_l` | task-aware, đã qua adapter, thay đổi theo layer | nén qua `dp=16`, có thể mất subtle MRI signal, feedback dễ dư thừa | mạnh hơn cho local correction nếu bus thật sự chứa thông tin hữu ích |
| `E0 + H_l` | global identity + local task context | nhiều tham số và hai latent basis khác nhau | có triển vọng nhất nếu fusion có alignment; dễ overfit nếu nối thẳng |

Do đó không nên xem E0 và DenseBus là hai implementation tương đương. Đây là
một factor khoa học cần được đo riêng.

## 4. Các hạn chế cần giải quyết

1. **Không có memory xuyên layer.** Generator lặp lại từ đầu; thông tin prompt
   hữu ích của layer trước bị bỏ.
2. **Prompt base độc lập.** `B_l` và `B_(l+1)` không phải old/new state cùng
   một coordinate system, nên truyền trực tiếp qua GRU có thể sai semantics.
3. **One-vector bottleneck.** Hàng nghìn patch token bị pool thành một vector
   `dp=16`, rồi một linear phải suy ra nhiều prompt có vai trò khác nhau.
4. **Prompt symmetry.** Các prompt nhận cùng context pool và chỉ khác nhau qua
   các cột của decoder; chúng không tự chọn các vùng MRI khác nhau.
5. **Low-rank delta.** Delta đi qua `dp=16`, nên subspace correction trong
   `D=768/1024` rất hạn chế.
6. **Pre/post latent mismatch.** Pre/channel và post/spatial adapter có encoder
   và basis riêng; concat raw vector không đảm bảo hai nguồn cùng hệ tọa độ.
7. **Post context bị trễ.** Ở layer `l`, post bus chỉ có history của các layer
   trước; không có post output hiện tại để condition prompt cùng block.
8. **Base và generator bias không identifiable.** Nếu `P_base` và `W_gen` đều
   có thành phần tĩnh trước cùng decoder, semantic information có thể chạy sang
   bias generator. Generator correction cần `bias=False` trong nhánh semantic.
9. **Additive update mù.** Mọi bệnh nhân đều nhận delta nhưng chưa có cơ chế rõ
   ràng để biết khi nào correction cần lớn hay nhỏ.
10. **Dynamic branch có thể collapse.** Generator nominally dynamic nhưng delta
    có thể nhỏ hơn base rất nhiều; khi đó model thực chất là static VPT.
11. **DA-VPT proxy bị lẫn identity.** Full prompt `B+delta(x)` thay đổi theo
    patient, không nên dùng làm class proxy cố định cho Proxy-Anchor.
12. **ML gradient có thể làm nhiễu adapter/generator.** Trong graph hiện tại,
    metric loss trên sample features có đường gradient qua MHSA về prompt và
    DenseBus, không chỉ regularize prompt.
13. **Batch nhỏ và thiếu positive.** DA-VPT/Proxy-Anchor trên physical B8 có
    class-positive scarcity; bốn batch B8 không được gọi là virtual batch 32.
14. **PCA có thể giữ variance nhưng bỏ signal bệnh học.** High variance không
    đồng nghĩa high class-discriminative signal; PCA basis phải fit đúng train
    scope và cần diagnostic.
15. **ViaPT probabilistic inference không ổn định mặc định.** Sampling Gaussian
    có thể làm cùng một volume cho nhiều prediction; run đầu phải dùng direct
    deterministic hoặc fixed sampling để dễ audit.

## 5. Kiến trúc candidate đã duyệt

Tất cả candidate dùng cùng notation:

```text
D       = backbone embedding dimension
M       = số prompt đưa vào mỗi layer
H_l     = DenseBus context/token history tại layer l
B_l     = semantic base prompt tĩnh, shape (M, D)
Z_l     = prompt output sau MHSA, được giữ lại nếu architecture có memory
Delta_l = patient-conditioned correction trong D-space
```

### C0 — Current context baseline

```text
c_l     = Pool(H_l)
delta_l = G_l(c_l)
P_l     = B_l + gate_l * U_delta(delta_l)
MHSA([P_l, X_l])
discard prompt output
```

Có hai control cần tách:

- `C0-static`: chỉ `B_l`, generator off;
- `C0-current`: graph hiện tại, generator chạy từng layer.

Có thể chạy thêm `C0-current-two-phase` để đo riêng tác động training protocol,
nhưng không gọi đây là ViaPT. C0 là control để biết mọi candidate mới có thật sự
hơn pipeline hiện tại hay chỉ hơn một init yếu.

### C1 / A2 — ViaPT generator-only

**Mục tiêu:** cô lập instance-aware generator, chưa đưa PCA memory vào.

```text
E0 ──► G ──► instance prompts I_0
              │
dataset prompts S_0 ──┴──► P_0 = [I_0 ; S_0]

layer 1: P_0
layer l>1: S_l độc lập, không PCA, không prompt state từ layer trước
```

Generator chỉ chạy ở entry layer như ViaPT; các layer sâu dùng prompt static mới.
Như vậy C1 khác C0 ở nguồn `E0` và instance generation, nhưng chưa kiểm tra
propagation. C1 không được mô tả là full ViaPT.

**Điểm cần giữ công bằng:** tổng token `M` cố định giữa C1 và static control;
không vừa tăng số prompt vừa kết luận generator có ích.

**Rủi ro:** image token trước adapter có thể giàu thông tin nhưng chưa task-aware;
generator có thể học shortcut theo intensity/scanner thay vì KL-relevant anatomy.

### C2 / A3 — ViaPT propagation-only

**Mục tiêu:** kiểm tra PCA propagation mà không có instance generator.

```text
Z_0 = S_0                         # static prompt đầu tiên
P_l = concat(Phi_m(Z_(l-1)), S_new,l)  # l > 0
MHSA([P_l, X_l]) ──► Z_l
```

`Z_l` là prompt output sau attention và phải được giữ lại cho layer kế tiếp.
`Phi_m` giữ `m` principal coordinates cho mỗi prompt; `S_new,l` cung cấp phần
`D-m` để layer hiện tại còn khả năng thích nghi.

**Câu hỏi:** chỉ giữ memory của prompt output có cải thiện so với VPT-Deep
không? Nếu C2 không thắng C0-static, ViaPT full có thể không đáng mở rộng.

**Implementation note:** PCA basis phải được fit trên train-side prompt states
hoặc được khai báo là differentiable learned projection; không fit lại bằng
validation/test và không trộn basis của hai backbone.

### C3 / A1 — ViaPT full/direct

Đây là bản gần nhất với ViaPT paper và nên chạy **không DA-VPT trước**.

```text
E0 ──► G ──► (mu, sigma) ──► I_0
                              │
S_0 ──────────────────────────┴──► Z_0 = [I_0 ; S_0]

Z_(l-1) ──► PCA_m ── concat ──► learnable tail (D-m) ──► P_l
                                      │
                                      ▼
                                  MHSA ──► Z_l
```

Bản đầu tiên nên dùng generator deterministic/direct để giảm nhiễu inference.
Sau khi graph deterministic có evidence, mới thêm probabilistic variant:

```text
L = L_task + beta_KL * KL(N(mu, sigma^2) || N(0, I))
```

Nếu dùng sampling, phải chọn trước một trong ba chế độ: fixed samples, multi-round
average hoặc direct generation. Không dùng multi-round ở train rồi deterministic
ở test mà không ghi đó là một protocol khác.

**Điểm mạnh:** kiểm tra đồng thời global instance signal và balanced propagation.

**Điểm yếu:** nhiều moving parts; `E0` có thể noisy, PCA có thể bỏ low-variance
lesion signal, và prompt state sau MHSA hiện chưa tồn tại trong forward hiện tại.

### C4 / B1 — DenseBus generator + ViaPT propagation

**Mục tiêu:** giữ ưu điểm task-aware của DenseBus nhưng dùng propagation thật.

```text
Z_0 = static seed hoặc instance seed đã khai báo

memory_l = Phi_m(Z_(l-1))
tail_l   = T_l(H_l)                 # DenseBus -> D-m
P_l      = concat(memory_l, tail_l)
MHSA([P_l, X_l]) ──► Z_l
```

Ở đây DenseBus không sinh full prompt mới rồi discard; nó chỉ sinh phần
layer-specific tail. Phần đầu prompt được truyền từ layer trước qua PCA.

**Ưu điểm:** context đã qua adapter và có thể task-aware hơn `E0`.

**Rủi ro:** tail DenseBus và PCA coordinates là hai representation khác nhau;
phải có projection/normalization rõ ràng, không được giả định chúng tự nhiên
cùng basis. Đây là ViaPT-like hybrid, không phải exact paper implementation.

### C5 / B2 — DenseBus memory-conditioned residual

Đây là hướng cân bằng nhất cho pipeline `eviko_conv` hiện tại vì giữ semantic
base rõ ràng mà vẫn thêm memory xuyên layer.

```text
memory_l = R_l(Phi_m(Z_(l-1)))       # hoặc low-rank pool của Z_(l-1)
context_l = Pool/CA(H_l)
delta_l = G_l([memory_l ; context_l])
P_l = B_l + g_l * U_delta(delta_l)
MHSA([P_l, X_l]) ──► Z_l
```

Ở layer đầu, `memory_0` là zero/learned seed đã khai báo; từ layer sau, memory
được lấy từ prompt output thật của layer trước. `memory_l` chỉ condition generator,
không cộng trực tiếp vào `B_l`. Vì vậy semantic identity vẫn nằm ở `B_l`, còn
memory và DenseBus chỉ tạo adaptation.

**DA-VPT compatibility:** tốt nhất trong các hybrid. Proxy-Anchor dùng `B_l`
tĩnh; full `P_l(x)` chỉ đi vào MHSA/task path.

**Rủi ro:** route `Z_(l-1) -> generator -> MHSA -> Z_l` có thể trở thành feedback
loop dư thừa với DenseBus. Cần so C5 với stop-gradient memory và local-only
control nếu thấy gain hoặc instability bất thường.

#### C5 memory-full và C5 memory-delta

C5 có một quyết định còn mở: “memory của layer trước” nghĩa là gì. Hai phiên
bản phải được ghi thành ablation bắt buộc:

**C5-FULL — nhớ toàn bộ prompt output:**

```text
Z_(l-1)^out = prompt output sau MHSA layer l-1
s_l = R_l(Phi_m(Z_(l-1)^out))
Delta_l = G_l([context_l ; s_l])
```

Memory này chứa semantic base đã đi qua block trước, patient delta và biến đổi
của MHSA. Đây là bản gần tinh thần ViaPT nhất vì ViaPT propagate prompt output.
Nó giàu thông tin hơn nhưng có thể làm generator học lại static semantics hoặc
chịu ảnh hưởng của mismatch giữa hai layer.

**C5-DELTA — chỉ nhớ patient delta:**

```text
Delta_(l-1)^gen = generator output trước MHSA layer l-1
s_l = R_l(Phi_m(Delta_(l-1)^gen))
Delta_l = G_l([context_l ; s_l])
```

Trong bản này, memory là delta sinh ra bởi generator ở layer trước, không phải
`Z_(l-1)^out - B_(l-1)`. Không nên lấy phép trừ đó làm delta vì prompt output đã
bị MHSA biến đổi và `B_(l-1)` không còn cùng trạng thái.

C5-FULL là **bản chuẩn đầu tiên** vì faithful với ý tưởng propagation của ViaPT;
C5-DELTA là ablation quan trọng để kiểm tra memory có thực sự cần giữ cả
semantic/block output hay chỉ cần patient adaptation. Nếu C5-DELTA ngang hoặc
hơn C5-FULL, đó là bằng chứng thuận lợi cho nguyên tắc “base giữ semantic, delta
giữ patient variation” và cũng giảm nguy cơ memory shortcut.

### C6 / B4 + D4 — Global E0 state + local DenseBus delta

**Mục tiêu:** kiểm tra xem cần propagation prompt state hay chỉ cần một global
patient state dùng lại ở mọi layer.

```text
u       = G_global(E0)              # một state/global vector cho volume
c_l     = G_local(H_l)              # context local từng layer

delta_l = G_l([u ; c_l])
P_l     = B_l + gate_l * delta_l
MHSA([P_l, X_l])
```

Biến thể additive để tách nguồn rõ hơn:

```text
delta_global,l = G_global,l(u)
delta_local,l  = G_local,l(c_l)
P_l = B_l + g_global * delta_global,l + g_local * delta_local,l
```

C6 không có PCA prompt propagation thật. Nó là đối chứng quan trọng: nếu C6
ngang C3/C5, lợi ích có thể đến từ persistent global conditioning chứ không phải
PCA memory. Nếu C6 thua C5 nhưng C3 thắng, cross-layer prompt state có vẻ hữu ích
hơn một global vector cố định.

## 6. Các lựa chọn triển khai cần cố định trước run

### 6.1 Semantic base và delta

Bản corrected dùng:

```text
B_l        ∈ R^(M×D), trực tiếp trong backbone space
delta_l    ∈ R^(M×D), patient-conditioned
P_l        = B_l + update(delta_l)
```

Không đưa `B_l` và generator bias qua cùng decoder có bias rồi gọi `B_l` là
semantic object. Với generator correction, dùng `bias=False` hoặc chứng minh
được static shift không tồn tại.

`U_delta: dp -> D` ở các run low-rank chỉ là decoder của delta. Không dùng cùng
một `U_delta` để biến semantic base sang D nếu mục tiêu là giữ identity của base.

### 6.2 Update rule

Có ba update form, nhưng chỉ chọn một form trong mỗi wave:

**Residual scale-only control:**

```text
P_l,m = B_l,m + rho_l * Delta_l,m
rho_l = sigmoid(theta_rho_l)
```

`rho_l` là một scalar chung cho layer, init hiệu dụng khoảng `.02--.05`; chỉ
dùng ở control không gate.

**Prompt-wise gated residual:**

```text
g_l,m = sigmoid(MLP([B_l,m ; c_l,m]))
P_l,m = B_l,m + g_l,m * Delta_l,m
```

**GRU-inspired gated candidate:**

```text
r_l,m = sigmoid(W_r [B_l,m ; c_l,m])
z_l,m = sigmoid(W_z [B_l,m ; c_l,m])
d_l,m = tanh(W_d [r_l,m * B_l,m ; c_l,m])
P_l,m = B_l,m + z_l,m * U_delta(d_l,m)
```

Trong form trên, `r` reset ảnh hưởng candidate branch, `z` scale correction.
Không có hidden state xuyên layer thì không gọi là full GRU. Không dùng đồng
thời `rho`, `g` và GRU update vì không còn biết cơ chế nào điều khiển magnitude.

### 6.3 Cross-attention thay one-vector pool

Với semantic base query:

```text
q_l,m = W_Q LN(B_l,m)
K_l   = W_K LN(H_l)
V_l   = W_V LN(H_l)
a_l,m = softmax(q_l,m K_l^T / sqrt(r))
c_l,m = a_l,m V_l
```

Mỗi prompt có context riêng và attention map để diagnostic. `r=32/64` hoặc
`r=dp` là mức đầu tiên; không tăng Q/K/V capacity cùng lúc với dual-bus và loss
mới.

Cross-attention chỉ nên dùng ở C5 hoặc một ablation riêng trước. Với exact C3,
prompt input là ViaPT/PCA output, không tự động ghép thêm cross-attention vì sẽ
trộn hai giả thuyết.

### 6.4 DenseBus, E0 và causal ordering

Tại layer `l`, chỉ được dùng thông tin đã tồn tại trước khi prompt của layer đó
được đưa vào MHSA:

```text
E0                 có từ trước transformer
pre/local H_l      có trước MHSA layer l
post history       chỉ có post_0 ... post_(l-1)
post_l             không được dùng để tạo prompt cùng layer l
```

Nếu dùng dual source, ưu tiên `LN + projector` riêng rồi mới fuse. Không concat
raw pre/post bottleneck và không diễn giải gate `.5` là sample-aware fusion.

### 6.5 PCA và memory state

Implementation bắt buộc phải phân biệt:

```text
P_l^in  = prompt đưa vào MHSA layer l
Z_l^out = prompt output sau MHSA layer l
```

Với C2/C3/C4, `Z_l^out` phải được trả về và lưu trong forward pass. Không được
giữ lại chỉ prompt input rồi gọi đó là propagation. LayerNorm/tap point của
`Z_l^out`, PCA basis, detach hay không detach phải cố định trong config.

Nếu dùng PCA thực:

- fit basis bằng train-only states;
- lưu basis và explained variance vào artifact;
- không refit trên validation/test;
- ghi rõ PCA per-prompt hay shared across prompt/layer;
- kiểm tra `m=0` và `m=D` tái hiện đúng hai endpoint control.

### 6.6 Quy tắc chọn memory source

Memory source là một factor độc lập với context source:

| Variant | State truyền sang layer sau | Ý nghĩa |
|---|---|---|
| `memory=none` | không có | C0/current generator hoặc C5 không memory |
| `memory=full_output` | `Z_(l-1)^out` sau MHSA | giữ toàn bộ trạng thái prompt thực tế |
| `memory=generated_delta` | `Delta_(l-1)^gen` trước MHSA | chỉ giữ patient-conditioned update |

Không được gọi `memory=generated_delta` là “ViaPT chuẩn”; đó là thiết kế
delta-memory riêng của dự án. Ngược lại, `memory=full_output` không có nghĩa
delta được cộng trực tiếp vào base: memory chỉ condition generator, còn prompt
vẫn tạo theo `P_l=B_l+update(Delta_l)`.

## 7. Training overlays

### E1 — Two-phase static warm-up rồi mở dynamic branch

Đây là biến thể được ưu tiên vì giúp tách semantic learning khỏi adaptation:

**Phase 1 — static/base warm-up**

```text
generator/memory = off
train B/static prompts + head
adapter chỉ train nếu anchor protocol yêu cầu adapter calibration
```

**Phase 2 — dynamic adaptation**

```text
open generator/memory/gate/PCA tail
giữ nguyên backbone, data, loss và optimizer declaration
```

Trong 1–3 epoch đầu Phase 2 có thể freeze `B` để đo riêng generator; nếu dùng
freeze phải có paired control không freeze. Sau đó mới cho `B` tiếp tục học nếu
đó là mục tiêu model.

Paper ViaPT gốc nói end-to-end CE+KL, vì vậy luôn phải ghi `E1-two-phase` như
training overlay và có ít nhất một one-phase control khi claim protocol effect.

### E2 — Three-phase DA → delta → ViaPT memory

Đây là ablation cần thêm để tách đúng ba nguồn năng lực. Nó áp dụng trước hết
cho C5, nhưng có thể dùng cho C3/C4 nếu khai báo mapping tương ứng.

**Phase 1 — DA-VPT semantic base**

```text
memory = off
delta generator = off
train B_l + head (+ adapters theo anchor)
L = L_task + beta * L_ML(B_l, visual) + lambda * L_ML(B_l, CLS)
```

Mục tiêu là cho `B_l` học semantic/class geometry trước khi có patient branch.

**Phase 2 — mở delta, chưa mở memory**

```text
memory = off
P_l = B_l + update(Delta_l(context_l))
DA-VPT vẫn chỉ tác động lên B_l
```

Delta được học từ context hiện tại, nhưng chưa nhìn bất cứ prompt state nào của
layer trước. Phase này đo lợi ích của patient-conditioned correction độc lập.

**Phase 3 — mở ViaPT memory**

```text
memory = full_output hoặc generated_delta
Delta_l = G_l([context_l ; memory_l])
P_l = B_l + update(Delta_l)
DA-VPT vẫn chỉ dùng B_l
```

Phase 3 chỉ thêm memory; không đổi semantic proxy, context source, update rule,
loss hay số prompt. Vì vậy chênh lệch Phase 2 → Phase 3 mới được diễn giải là
giá trị của memory.

Mặc định thử `10/10/10` epoch trong tổng horizon 30, giữ một scheduler 30 epoch
và không restart optimizer/scheduler ở boundary. Các parameter mới được mở phải
được ghi rõ thời điểm unfreeze và optimizer state. Đây là protocol variant nên
phải có control `E1-two-phase` và one-phase nếu muốn kết luận training schedule.

Để tách thêm vai trò của DA, có thể chạy một arm phụ:

```text
3P-DA-warm-off: Phase 1 có DA; Phase 2/3 tắt DA, chỉ giữ L_task (+ L_KL)
```

Arm này không thay thế bản chính. Nếu tắt DA ở Phase 2 hoặc Phase 3, mọi gain
giữa các phase bị confound bởi objective schedule và không được gọi là gain của
delta/memory thuần túy.

### F1 — No DA-VPT

```text
L = L_task
```

Đây là track sạch đầu tiên cho C1–C6. Nếu dùng ViaPT probabilistic thì thêm
`beta_KL * L_KL`; KL của ViaPT là regularization phân phối generator, không phải
DA-VPT Proxy-Anchor.

### F2 — DA-VPT chỉ trên static semantic base

```text
L = L_task
  + beta   * L_ML(B_static, visual_features)
  + lambda * L_ML(B_static, CLS)
```

Không dùng `B + delta(x)` hoặc instance prompt làm class proxy. Dynamic prompt
chỉ nhận gradient task, trừ khi một experiment riêng cố ý đo ML sample-path
gradient.

Đối với C5/C6, `B_l` là proxy rõ ràng. Đối với exact C3, phần `P_dom` tĩnh là
ứng viên proxy; phần `P_inst` phải bị loại khỏi ML proxy. Nếu số prompt static
không phủ được năm grade, phải ghi rõ semantic mapping thay vì âm thầm gọi
chúng là class proxies.

### F3 — DA-VPT warm-start rồi tắt

```text
Phase 1: static/base + DA-VPT
Phase 2: mở generator/PCA/memory, tắt DA-VPT
         train L_task (+ L_KL nếu dùng ViaPT probabilistic)
```

F3 kiểm tra DA-VPT có chỉ cần khởi tạo semantic geometry hay phải tiếp tục kéo
prompt trong quá trình dynamic adaptation. Nó không được gộp với F2 trong cùng
một run.

### 7.4 Quy ước số prompt để không tạo confound

Có hai family nên giữ riêng:

1. **Clean ViaPT family:** tổng `M=5` prompt, không DA ở wave đầu; `lambda`
   instance chọn trước, khởi đầu `lambda=1/2`.
2. **DA hybrid family:** dùng `M_sem=5` semantic prompt + `M_inst=2` instance
   prompt nếu muốn giữ đủ năm semantic roles; static control phải có cùng tổng
   bảy prompt, trong đó 5 prompt guided và 2 prompt unguided.

Không so trực tiếp một model 5 prompt no-DA với model 7 prompt có DA rồi quy
toàn bộ chênh lệch cho DA. Nếu muốn giữ tổng `M=5` ở DA family, phải chấp nhận
mapping class không còn one-prompt-per-grade và báo đó là ablation khác.

## 8. Queue thực nghiệm hợp nhất

Queue dưới đây là thứ tự nghiên cứu, không phải lệnh launch tự động. Mỗi node
chỉ chạy sau khi kiểm tra artifact/dependency và preflight tương ứng.

### Wave 0 — controls

| ID | Cấu hình | Mục đích |
|---|---|---|
| W0-S | `C0-static` hoặc static semantic anchor S | Mốc prompt không dynamic |
| W0-C0 | current DenseBus generator, one-phase | Mốc context-aware hiện tại |
| W0-C0-2P | current graph + E1 | Tách architecture effect khỏi warm-up effect |

Nếu S là checkpoint lịch sử/test-oracle chưa qualified, phải tạo current-source
anchor theo validation rule trước khi dùng nó làm parent cho wave sau.

### Wave 1 — tách hai thành phần ViaPT

Mặc định `F1 no-DA`, `E1 two-phase`, `M=5`, direct deterministic generator,
`m=128` khi propagation được bật trên native 3DINO `D=1024`.

| ID | Candidate | Thành phần được bật | Câu hỏi |
|---|---|---|---|
| W1-A2 | C1 generator-only | `E0 -> instance generator`, không PCA | Instance generator riêng có ích không? |
| W1-A3 | C2 propagation-only | PCA propagation, không instance generator | Memory/preservation riêng có ích không? |
| W1-A1 | C3 full/direct | Cả generator và PCA | Hai thành phần có bổ trợ nhau không? |

Không mở probabilistic sampling, DA loss, dual-bus hay cross-attention trong
wave này. Nếu budget chỉ cho một run, ưu tiên C3 nhưng phải đánh dấu rằng
attribution C1/C2 chưa được xác nhận.

### Wave 2 — hybrid với pipeline hiện tại

Giữ cùng protocol và `F1/E1` như Wave 1; chỉ đổi architecture:

| ID | Candidate | Câu hỏi |
|---|---|---|
| W2-B1 | C4 DenseBus tail + PCA carry | DenseBus task-aware có thay được E0 generator trong ViaPT không? |
| W2-B2 | C5 memory-conditioned residual | Memory giúp generator hiện tại mà vẫn giữ semantic base không? |
| W2-B4D4 | C6 global E0 + local DenseBus | Global state + local delta có đủ, không cần PCA state không? |

Ưu tiên thực dụng: `C5` trước nếu mục tiêu là cải thiện code hiện tại; ưu tiên
`C3 -> C2 -> C5 -> C6` nếu mục tiêu là nhanh chóng phân biệt cơ chế chính.

### Wave 3 — overlays DA-VPT trên winner

Chỉ lấy winner của Wave 1/2 theo validation rule và diagnostics, sau đó chạy:

| ID | Overlay | Mục đích |
|---|---|---|
| W3-F1 | no DA | Đối chứng sạch; đã có trong wave đầu nhưng phải giữ làm anchor |
| W3-F2 | DA chỉ trên static base | DA-VPT có bổ sung semantic value mà không phá dynamic identity? |
| W3-F3 | DA warm-start rồi tắt | DA chỉ cần để initialize hay cần hoạt động suốt training? |

Sau khi có winner architecture, thêm các arm memory/training sau:

| ID | Arm | Câu hỏi |
|---|---|---|
| W3-MF | winner + `memory=full_output` | ViaPT-style full prompt state có giúp không? |
| W3-MD | winner + `memory=generated_delta` | Chỉ patient delta có đủ để làm memory không? |
| W3-3P | winner + E2 three-phase | DA base → delta → memory có tốt hơn E1 không? |
| W3-3P-off | E2 nhưng DA tắt sau Phase 1 | Tách warm-start DA khỏi DA duy trì |

Nếu F2/F3 không vượt F1 trong cùng seed và cùng checkpoint rule, không tiếp tục
mở DA-VPT vào mọi architecture. Nếu DA vẫn có lợi, mới test batch-memory hoặc
detached ML branch; đó là một nhánh nghiên cứu khác, không lẫn với ViaPT.

### Wave 4 — confirmation

Candidate thắng chỉ được gọi là model mạnh sau:

1. fresh replay và resume qualification đạt tier cần thiết;
2. repeat tối thiểu seed `42/43/44`;
3. checkpoint chọn bằng validation, test một lần/seed;
4. báo paired prediction, QWK, MAE, macro F1/AUC, calibration và per-class
   recall;
5. so với DenseNet121 và static/raw VPT trong cùng reporting protocol.

## 9. Ma trận ablation tối thiểu và cách đọc

Các contrast phải được giữ trước khi chạy:

| Contrast | Diễn giải được |
|---|---|
| `C0-static` vs `C0-current` | Dynamic DenseBus generator có ích không |
| C1 vs static control | Instance generator từ `E0` |
| C2 vs static control | PCA prompt propagation |
| C3 vs C1/C2 | Tương tác generator + propagation |
| C4 vs C3 | DenseBus context thay E0 generator |
| C5 vs C0 | Memory-conditioned generator so với generator không memory |
| C5 `memory=full_output` vs `generated_delta` | Nhớ toàn bộ prompt state hay chỉ patient update |
| C6 vs C5/C3 | Global persistent state so với prompt/PCA memory |
| residual vs gated residual | Update magnitude có cần patient/prompt-specific gate không |
| C3 `m=0/D` vs `m` trung gian | Endpoint VPT-Deep/Shallow và giá trị balanced propagation |
| F1 vs F2 | DA trên static base có thêm semantic value không |
| F2 vs F3 | DA cần hoạt động cả quá trình hay chỉ warm-start |
| E1 vs E2 | Mở delta và memory cùng lúc hay theo ba phase |
| E2 vs E2-DA-warm-off | DA cần duy trì sau khi base đã warm-start không |

Không được dùng một contrast để trả lời nhiều dòng nếu các dòng còn lại chưa
được kiểm soát. Ví dụ C3 tốt hơn C0 không chứng minh PCA tốt hơn generator,
vì C3 đồng thời đổi nguồn context, instance branch và layer propagation.

## 10. Diagnostics bắt buộc

### 10.1 Prompt và memory

- `||B_l||`, `||Delta_l||`, `||update_l||`, ratio update/base theo layer, prompt,
  patient;
- cosine giữa static base và full prompt;
- cosine giữa các prompt và giữa các prompt update;
- `rho`, gate mean/std, saturation và entropy;
- cross-attention entropy và pairwise similarity attention map;
- PCA explained variance, retained dimension `m`, norm trước/sau PCA;
- cosine/CCA giữa `Z_(l-1)` và `Z_l` sau propagation;
- memory source (`full_output` hay `generated_delta`), memory norm và cosine với
  base/delta cùng layer;
- memory-to-delta contribution, tức chênh lệch candidate khi zero memory;
- số parameter trainable và VRAM/step time.

### 10.2 Dynamic usefulness

- prediction disagreement static-vs-dynamic;
- entropy, margin, calibration;
- novelty kNN/Mahalanobis trong frozen CLS hoặc pre-context space;
- metric theo novelty quantile và theo KL grade;
- gate/update theo correctness và confidence.

Gate lớn không tự động có nghĩa “bệnh nhân đặc biệt”. Dynamic branch chỉ được
coi là có giá trị nếu update không collapse, prompt attention không đồng nhất,
và gain có quan hệ hợp lý với ca khó/novelty hoặc calibration.

### 10.3 Gradient routing

Ghi riêng gradient norm từ task và ML tới:

```text
static base B
generator/memory
delta decoder
DenseBus/adapter
```

Nếu F2 tốt/xấu bất thường, chạy diagnostic detach ML sample feature trước khi
kết luận DA-VPT có tác dụng semantic. Đây là diagnostic overlay, không phải
thay đổi mặc định của kiến trúc.

## 11. Tiêu chí chọn architecture

1. **Primary:** validation Accuracy theo protocol đã khai báo.
2. **Secondary:** validation QWK, MAE, macro F1, per-class recall và calibration.
3. **Tie-break:** paired prediction tốt hơn, ít gate saturation/collapse hơn,
   complexity và trainable parameter thấp hơn.
4. **Reject:** dynamic branch gần zero, attention map collapse, gain chỉ xuất
   hiện trên train hoặc thay đổi mạnh khi checkpoint rule đổi.
5. **No winner:** nếu chênh lệch nhỏ hơn noise one-seed và diagnostics không
   phân biệt được, giữ architecture đơn giản hơn và chuyển sang seed repeat.

Không dùng test-best Accuracy để chọn parent cho wave kế tiếp. Các con số
test-oracle cũ chỉ là screening evidence và phải được gắn nhãn.

## 12. Implementation contract trước khi code

Trước khi thêm launcher hay sửa module, cần chốt trong config/log:

```text
architecture: C0/C1/C2/C3/C4/C5/C6
context source: E0 / pre DenseBus / post history / E0+pre
generator: direct deterministic / probabilistic fixed-sample
M, lambda, m, PCA basis scope and tap point
update: residual rho / gated residual / GRU-inspired
memory: none / PCA prompt state / global E0 state
memory source: full_output / generated_delta / none
DA proxy: none / static-only / warm-start-only
training: one-phase / E1 two-phase / E2 three-phase
phase boundaries: explicit epoch-1 and epoch-2
```

Forward contract cho candidate có propagation:

```python
for l, block in enumerate(backbone.blocks):
    prompt_in = prepare_prompt(l, base, previous_prompt_out, context)
    attn_out = block.attn(torch.cat([prompt_in, image_tokens], dim=1))
    prompt_out, image_out = split_prompt_and_image(attn_out)
    previous_prompt_out = prompt_out
```

Actual code hiện đang discard `prompt_out` sau MHSA, nên C2/C3/C4 không phải
drop-in flag đơn giản. C5 có thể dùng memory low-rank từ prompt output sau khi
thêm state này; C6 ít intrusive hơn vì chỉ giữ global `u` từ E0.

Nếu chọn `memory=generated_delta`, code cần lưu delta generator trước MHSA thay
vì cố suy ra delta bằng cách trừ `B` khỏi prompt output. Hai artifact này phải
được log riêng để không nhầm “memory full prompt” với “memory patient delta”.

Không được thêm code bằng cách dùng output prompt của layer trước nhưng vẫn gọi
đó là “generator mỗi layer”; hai graph này là hai hypothesis khác nhau.

## 13. Các điều không làm

- Không gộp DA-VPT loss với ViaPT KL loss dưới cùng tên “metric regularization”.
- Không dùng full dynamic prompt làm Proxy-Anchor class proxy.
- Không gọi `4 x physical batch 8` là batch 32 cho Proxy-Anchor.
- Không thay sampler, augmentation, batch, loss và architecture trong cùng một
  ablation.
- Không dùng post bus hiện tại để condition cùng layer như thể nó causal.
- Không gọi GRU-inspired update là recurrent memory khi không có hidden state.
- Không fit PCA bằng validation/test hoặc dùng test để chọn `m`/checkpoint.
- Không so C1/C2/C3 khác tổng số prompt rồi gán chênh lệch cho ViaPT.
- Không báo G2/G3/G4 cũ là winner khi artifact chưa hoàn tất.
- Không launch GPU job, resume artifact hoặc sửa code chỉ dựa trên file plan này;
  trước đó phải kiểm tra process, command, hash và được yêu cầu triển khai.

## 14. Kết luận vận hành

Kế hoạch có một nhánh khoa học sạch và một nhánh cải tiến pipeline:

```text
Nhánh sạch:   C1 generator-only → C2 propagation-only → C3 full ViaPT
Nhánh hybrid: C4 DenseBus+PCA → C5 memory-conditioned → C6 E0+local delta
DA overlay:   F1 no-DA → F2 static-base DA → F3 DA warm-start/off
```

Nếu cần một kiến trúc bắt đầu ngay sau controls, chọn **C5-FULL**: nó thêm
memory thật và vẫn bảo toàn semantic base. Ngay sau đó chạy **C5-DELTA** để
kiểm tra memory có cần chứa toàn bộ prompt output hay chỉ patient update.

Nếu cần kiểm tra đúng đóng góp của ViaPT, chọn **C3**, không DA, deterministic,
rồi đối chiếu C1 và C2. Nếu cần biết global image signal có đủ thay memory
không, chạy **C6**. Nếu muốn kiểm tra curriculum rõ nhất cho DA-VPT + ViaPT,
chạy **E2 three-phase** trên winner C5/C3: DA base → delta → memory.

Thứ tự ưu tiên thực dụng là:

```text
C0 controls → C3/C2 → C5-FULL → C5-DELTA → C6
                              ↓
                       F2 / F3 hoặc E2 trên winner
                              ↓
                         seed repeat và Q-gate
```

Mọi kết luận cuối cùng phải dựa trên validation-selected, reproducible,
multi-seed evidence; không dựa trên một test-best legacy row.

## 15. Tài liệu liên quan

- `docs/now/PROJECT_STATE.md`
- `docs/now/CONTEXT_AWARE_VPT_REDESIGN.md`
- `docs/now/CONTEXT_AWARE_VPT_15_RUN_PLAN.md` — queue context lịch sử, dùng để đối chiếu
- `docs/now/PHASE1_PHASE2_RUN_DESIGN_20260814.md` — provenance Phase 1/2 lịch sử
- `docs/now/THREE_CONTEXT_VPT_BLOCK_DIAGRAM_SPEC.md`
- `docs/now/DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md`
- `docs/now/REPRODUCIBILITY_QUALIFICATION_PROTOCOL_20260820.md`
- `code/eviko_conv/ext/vpt.py`
- `code/eviko_conv/model.py`
- `docs/paper/DA-VPT.pdf`
- `docs/paper/ViaPT.pdf`

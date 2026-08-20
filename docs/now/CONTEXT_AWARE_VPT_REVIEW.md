# VPT hiện tại và review kiến trúc Context-Aware VPT

> Ghi lại sau khi đọc `docs/now/*.md`, các paper DA-VPT/EViKO/GAViKO/EViKOv4 và
> toàn bộ `code/eviko_conv/`. Snapshot tài liệu: 2026-08-11.
>
> Quy ước: **Measured** là số đã có trong artifact/doc; **Code** là suy ra trực
> tiếp từ graph hiện tại; **Hypothesis** là lý giải cần ablation xác nhận.

## 1. Hai họ VPT không được gộp tên

### 1.1 Nhánh chính hiện tại: raw VPT-Deep + DA-VPT-inspired trên 3DINO

Đây là nhánh thực nghiệm chính, chạy trên native 3DINO ViT-L/24 với exact
v3-legacy adapter, learned weighted dense bus W24 và focal loss. Mỗi block có
prompt riêng; prompt được nối sau `Norm1`, trước MHSA, rồi bị bỏ sau MHSA.
Semantic metric loss dùng prompt để kéo/đẩy representation patch và CLS theo
nhãn KL. Đây là **DA-VPT-inspired**, không phải reproduction sát paper DA-VPT:
batch vật lý là 8, task loss là focal, adapters cũng được train, `M` chỉ 3/5 và
không có warm-up 10 epoch hay unguided prompt M10 trong sweep hiện hành.

Cấu hình được chọn theo exploratory test Accuracy trong joint sweep là
`G2_joint_c050`:

| Thành phần | Giá trị |
|---|---|
| Prompt | 3 raw deep prompts/block, cả 3 đều guided |
| Prompt-task gradient | on |
| Prompt vào head | on |
| Metric-guided layers | 3 block cuối |
| Metric pooling | mean trên patch output theo volume |
| Weights | `beta=lambda=.05` |
| Kết quả `best_acc` | 67.11% Accuracy, 82.40% QWK |

Các trục đã sàng lọc gồm raw M5 không ML; `beta=lambda` .025/.05/.075; chặn
task gradient vào prompt; đưa prompt cuối vào head; guide 1/3/6/9 block cuối;
M3 so với M5; joint M3; M5 probe G4; và H1 tách `beta=.10, lambda=.02`.
M10 (5 guided + 5 unguided) đã bị hủy, không phải run hiện có.

Hướng DA-VPT tiếp theo, chưa phải implementation hoàn chỉnh, là class-balanced
cross-batch memory (XBM) cho metric loss, sau đó kiểm tra frozen-adapter hoặc
detach ML sample branch. Đây là cách xử lý thiếu positive của KL4 trong B8;
không gọi gradient accumulation là DA-VPT batch 32.

### 1.2 Nhánh song song: Context-Aware VPT của EViKO-v4

Nhánh này sống trong `eviko_conv/model.py` và `ext/vpt.py`. Nó không dùng raw
prompt làm prompt chính, mà sinh prompt theo từng MRI từ bottleneck adapter:

$$
c_l=Pool(\mathrm{bus}_l),\qquad
P_l=U\bigl(P_{base,l}+W_l(c_l)\bigr).
$$

Prompt cũng được nối trước MHSA rồi bỏ ra sau MHSA. Nếu bật ML trong context
mode, proxy semantic là `U(P_base)` tĩnh, cố ý không dùng delta phụ thuộc bệnh
nhân làm class identity.

Các biến thể code hỗ trợ:

| Nhóm | Biến thể |
|---|---|
| Nguồn context | `local`; `densebus`/`prebus`; `postbus`; `both` (pre local + pre bus, legacy); `dualbus_gated` (pre + post) |
| Pool | attention pool hoặc mean pool |
| Decoder `U` | share với pre-adapter up-projection hoặc up riêng (`noshare`) |
| Generator | dynamic `P_base + W_gen(context)` hoặc static-only (freeze `W_gen`) |
| Metric-loss feature | post-MHSA (`attn`), Q/K, hoặc embedding thô |

Thiết kế manuscript EViKO/GAViKO tham vọng hơn code v4: local self-attention,
global/local cross-attention, CLS-conditioned fusion gate và prompt relevance
estimator. `eviko_conv` hiện là bản gọn hơn: bus bottleneck -> một pooled vector
`dp` -> linear generator -> prompt. Vì vậy không nên mô tả implementation hiện
tại là full CGPR/PCF/PRE của manuscript.

## 2. Context-aware VPT hiện tại thực sự làm gì

Trong forward block `l`, pre-adapter chạy trước MHSA và append bottleneck của
nó vào `hist_pre`. Generator dùng pre history trước layer hiện tại qua
`hist_pre[:-1]`; khi chưa có dense history thì fallback về bottleneck local.
`postbus` chỉ thấy `post_0...post_{l-1}`, vì post-adapter của layer hiện tại chưa
tồn tại tại thời điểm tạo prompt. Vì thế post context luôn trễ ít nhất một block.

Với dual bus, code hiện làm:

$$
g_l=\sigma(G_l([c_l^{pre};c_l^{post}])),\qquad
c_l=[g_lc_l^{pre};(1-g_l)c_l^{post}],
$$

rồi chỉ một linear `W_gen` biến context `2dp` thành `M*dp`. Gate là một scalar
mỗi layer, không phải gate theo prompt, theo channel hay theo spatial token.

Một chi tiết quan trọng: prompt zero không bảo đảm MHSA giữ nguyên output cũ;
zero prompt vẫn thay denominator của softmax attention và Q/K/V bias có thể làm
K/V của zero embedding khác zero. `P_base` và bias của `W_gen` cũng là hai hạng
tĩnh không identifiable; docs checkpoint audit ghi cosine gần 1 giữa hai hạng.

## 3. Vì sao pre/channel bus-only + shared up có thể đang tốt nhất

**Measured.** Trong kết quả v4 đã ghi, `prebus_share` đạt khoảng 66.08 Accuracy
và 82.44 QWK, là context/densebus variant tốt nhất theo Accuracy trong nhánh đó.
`dualbus_gated_noshare` có khoảng 65.89/82.49; dualbus shared khoảng
65.10/81.68. Các con số chỉ là một seed và không đủ để chứng minh main effect.

### 3.1 Pre/channel context phù hợp điểm can thiệp MHSA hơn post/spatial context

**Code.** Prompt sẽ trực tiếp sửa MHSA của block `l`. Pre adapter cũng nhận
`Norm1(x_l)` và là residual song song với attention; bottleneck pre vì vậy gần
với representation mà Q/K/V sắp xử lý. Channel attention trên pre branch có
thể đóng vai trò chọn/tái cân bằng feature channel trước attention.

**Hypothesis.** Một context pre có cùng thời điểm và cùng "ngôn ngữ" với MHSA
là prior hợp lý để sinh prompt. Post/spatial adapter được xây từ `Norm2` sau
attention + residual và hoạt động song song FFN: nó mã hóa feature khác về
ngữ nghĩa, lại bị trễ một block khi dùng cho prompt. Đưa nó vào cùng generator
có thể thêm tín hiệu nhiễu hơn là bổ sung thông tin.

### 3.2 Fused bus hiện chưa thực sự fusion được hai latent bases

**Code.** Pre và post adapter có down/conv/attention độc lập, nên bottleneck
`dp=16` của chúng không có lý do mặc định để cùng hệ tọa độ. Dual branch chỉ
nhân hai vector với scalar gate rồi concatenate. Linear `W_gen` phải đồng thời
học alignment hai bases, chọn nguồn, và giải mã `M` prompt từ ít dữ liệu KOA.

**Hypothesis.** Scalar gate gần 0.5 đã đo được (`mean≈0.5046`, `std≈0.0068`)
gợi ý fusion không chọn được nguồn theo mẫu; nó hành xử gần concatenation 50/50.
Nếu pre đã là tín hiệu đúng thời điểm, thêm post stale/misaligned sẽ làm xấu
signal-to-noise. Điều này giải thích tại sao dual bus có thể không thắng, nhưng
chưa chứng minh post bus vô ích trong một fusion đã căn chỉnh tốt.

### 3.3 Shared up là regularization và có thể là một curriculum có lợi

**Code.** Với dense adapter mặc định, shared mode tham chiếu đúng `up: dp -> D`
của pre adapter ở layer 0 (`pre.adapters[0].up`); mọi prompt layer cùng dùng
mapping này. Adapter đó học decoder từ bottleneck pre qua residual task path;
prompt generator phải dùng cùng mapping. Điều đó ép context prompt nằm trong
subspace mà adapter đã học để inject vào frozen backbone, giảm parameter và
tránh một decoder prompt tự do khác hoàn toàn.

**Hypothesis.** Với data nhỏ, sharing tạo inductive bias tốt: `P_base`/delta
không chỉ học prompt arbitrary mà phải dùng feature directions đã hữu ích cho
pre-adapter. Vì adapter up zero-init và được task path kích hoạt trước, sharing
còn tạo một curriculum nhẹ: generator không inject private random prompt mạnh
ngay từ đầu, trong khi shared decoder dần được adapter calibrate. Điều này có
thể ít phá frozen 3DINO/ViT hơn raw hoặc private prompt path.

### 3.4 Nhưng chưa được phép kết luận “sharing gây ra gain”

So sánh hiện có bị confound quan trọng:

- shared up là adapter up zero-init;
- private up được Xavier-init để tránh dead branch;
- `P_base` và `W_gen` đều zero-init;
- zero prompt không exact identity ở attention.

Do đó share/noshare đang thay đổi đồng thời parameter tying, khả năng nhận
gradient lúc đầu, cường độ perturbation MHSA và quỹ đạo optimization. Kết quả
tốt của `prebus_share` phù hợp các lý giải trên, nhưng chưa tách được chúng
thành causal claim.

## 4. Các cải tiến nên ưu tiên

### 4.1 Sửa phép so sánh trước khi tăng độ phức tạp

1. Lập ablation share vs private có cùng khởi tạo/scale và cùng cơ chế gate;
   log norm prompt, norm `W_gen(context)`, thay đổi attention output và gradient
   riêng cho `P_base`, generator, up, adapter.
2. Loại bias của `W_gen` nếu giữ `P_base`: `W_gen(..., bias=False)`. Khi đó
   `P_base` là anchor tĩnh duy nhất, delta thật sự phụ thuộc context.
3. Có control static `P_base` cùng mọi hyperparameter. Nếu dynamic không thắng
   static, không nên gọi nó context-aware có hiệu quả.
4. Chọn checkpoint bằng validation rule chốt trước và lặp seed cho ít nhất
   baseline prebus-share với một biến thể sửa, không tiếp tục full factorial.

### 4.2 Fusion pre/post theo hướng asymmetric và aligned

Đừng cho pre/post đối xứng rồi hy vọng one-scalar gate tự hiểu chúng. Giữ prebus
làm base và thêm post như residual có thể học được:

$$
z_{pre}=\phi_{pre}(c_{pre}),\quad z_{post}=\phi_{post}(c_{post}),\quad
P=U(P_{base}+W_{pre}z_{pre}+\gamma_l W_{post}z_{post}).
$$

Ở đây `phi_pre`, `phi_post` là LayerNorm + projector riêng đưa hai latent bases
về một common dimension; `gamma_l` nên khởi tạo để ưu tiên pre. Có thể dùng gate
theo prompt/channel thay scalar, nhưng chỉ sau ablation aligned residual đơn
giản. Post context cũng nên được ghi rõ là one-layer-delayed signal, không gọi
là context đồng thời của block.

### 4.3 Tăng capacity đúng chỗ: pooling theo prompt thay vì một vector chung

Attention pooling hiện nén 1,000 patch token thành đúng một vector `dp=16`, rồi
tạo tất cả M prompt từ các linear view của cùng vector. Một cải tiến nhẹ hơn
full cross-attention là M learned queries, mỗi query pool patch bottleneck thành
một context riêng. Khi đó prompt khác nhau mới có cơ hội nhìn anatomical cue
khác nhau. Chỉ nên thử sau static/dynamic và fair-sharing control, vì capacity
thêm cũng tăng nguy cơ overfit.

### 4.4 Kiểm soát perturbation attention một cách minh bạch

Nếu cần exact pretrained identity tại init, zero embedding là không đủ. Có thể
interpolate output attention không prompt và có prompt bằng một gate khởi tạo 0;
điều này giữ identity exact nhưng prompt chỉ nhận gradient sau khi gate mở. Một
biến thể thực dụng là stage-wise: train gate/head ngắn trước, rồi mở prompt/
generator; cần log tốc độ mở gate. Đây là trade-off optimization, không phải
fix miễn phí.

## 5. Thứ tự thử nghiệm tối thiểu

1. `prebus_share` hiện có (baseline) vs static-only cùng protocol.
2. Dynamic prebus với `W_gen.bias=False`, context normalization và logging.
3. Fair private-up vs shared-up trên graph/initialization đã cân bằng.
4. Aligned post-residual trên pre baseline; chỉ tiếp tục nếu thắng validation
   ổn định qua seed.
5. Per-prompt pooling, chỉ nếu bước 2 chứng minh dynamic context có ích.

Kết luận làm việc: `channel/pre bus + shared up` là winner hợp lý vì nó vừa
causal-aligned với MHSA vừa bị regularize mạnh, còn dual/fused bus hiện thêm
post-spatial context trễ và chưa được căn chỉnh. Tuy nhiên đó mới là hypothesis
phù hợp với graph và one-seed result; thí nghiệm fair sharing + static control
là điều kiện cần trước khi biến nó thành claim kiến trúc.

# Thiết kế lại Context-Aware VPT từ đầu

> Mục tiêu: tách semantic prompt tĩnh kiểu DA-VPT khỏi patient-conditioned
> adaptation, và kiểm tra từng lựa chọn kiến trúc bằng experiment có control.
> Không dùng kết quả cũ để mặc định một kiến trúc là đúng.

## 1. `W_gen` hiện là gì?

Trong `eviko_conv/ext/vpt.py`, với layer `l`, số prompt `M`, bottleneck `dp`
và embedding backbone `D`, generator hiện có:

$$
P_{base,l}\in\mathbb{R}^{M\times dp},\qquad
W_{gen,l}:\mathbb{R}^{d_c}\rightarrow\mathbb{R}^{Mdp}.
$$

Với context của bệnh nhân `c\in\mathbb{R}^{d_c}`, code thực hiện đúng theo
thứ tự sau:

$$
\Delta_l(c)=\mathrm{reshape}(W_{gen,l}(c))\in\mathbb{R}^{M\times dp},
$$
$$
P^{bott}_l(c)=P_{base,l}+\Delta_l(c),
$$
$$
P_l(c)=U(P^{bott}_l(c))\in\mathbb{R}^{M\times D}.
$$

`U` là `up: dp -> D`. Vì vậy câu trả lời chính xác là: **base prompt và
generated delta được cộng ở bottleneck, trước cùng một `up` projection**; chúng
không được project riêng rồi mới cộng. Trong shared mode, `U` là đúng pre-adapter
up-projection ở layer 0; trong no-share mode, `U` là projection riêng của
generator.

Nếu Linear có bias, phép triển khai đầy đủ là:

$$
P_l=W_U(P_{base,l}+W_Gc+b_G)+b_U.
$$

Hệ quả: `P_base` và `b_G` là hai thành phần tĩnh cộng ở cùng bottleneck nên
không identifiable. Mọi chuyển dịch `a` từ `b_G` sang `P_base` giữ output không
đổi. Nếu muốn `P_base` thực sự là semantic backbone, `W_gen` nên `bias=False`.

Trong context DA-VPT hiện tại, proxy dùng cho metric loss là `U(P_base)` tĩnh,
không phải full prompt `U(P_base+delta)`. Đây là quyết định đúng về semantic
identity: delta là adaptation theo bệnh nhân, không nên trở thành class proxy.
Tuy nhiên ML vẫn có gradient gián tiếp tới delta qua post-MHSA sample features,
vì full prompt đã tác động MHSA.

## 2. Các side effect/coupling cần coi là hypothesis

Không phải tất cả đều chắc chắn gây hại. Đây là danh sách các confound hoặc cơ
chế có thể làm kết quả khó diễn giải; mỗi mục cần diagnostic hoặc ablation.

| # | Side effect/coupling | Cơ chế |
|---:|---|---|
| 1 | One-vector bottleneck | 1,000 patch token bị pool thành một vector `dp=16`, rồi linear phải suy ra M prompt có semantic khác nhau. |
| 2 | Prompt symmetry | M prompt chỉ là M lát cắt tuyến tính của cùng one context; không có query/attention riêng để mỗi prompt tìm vùng MRI khác nhau. |
| 3 | Low-rank delta | Delta sau `U` nằm trong subspace hạng tối đa `dp`; với `dp=16`, tính linh hoạt ở D=768/1024 bị hạn chế. |
| 4 | Base/generator-bias non-identifiability | `P_base` và bias `W_gen` đều là hạng tĩnh trước `U`; không biết semantic information nằm ở đâu. |
| 5 | Blind additive update | Mọi bệnh nhân nhận full additive delta; chưa có đại lượng biểu thị độ lệch bệnh nhân so với semantic base. |
| 6 | Pre/post basis mismatch | Hai adapter có encoder/conv/attention riêng; vector dp của chúng không mặc định cùng hệ tọa độ. |
| 7 | Post context stale | Prompt layer l không thể dùng post output l; post bus chỉ mang block cũ. |
| 8 | Scalar fusion gate quá thô | Một scalar/layer vừa chọn source, vừa scale tất cả M prompt và mọi feature dimension. |
| 9 | Gate collapse | Gate gần hằng 0.5 nghĩa là dual-bus có thể chỉ là concat mềm, không phải sample-aware fusion. |
| 10 | Share/no-share confounded | Sharing thay đổi tying, số tham số, khởi tạo và timeline gradient, không chỉ thay đổi “có share hay không”. |
| 11 | Zero prompt không identity | Nối zero prompt vẫn thay softmax denominator/QKV bias, nên zero-init không đồng nghĩa frozen backbone output không đổi. |
| 12 | Dynamic branch collapse | `W_gen(context)` có thể rất nhỏ so với base; architecture nominally dynamic nhưng vận hành static. |
| 13 | Feedback/redundancy | bus -> generator -> MHSA -> token -> bus block sau tạo route lặp với adapter residual route. |
| 14 | ML/task gradient conflict | Base được semantic-guide nhưng metric loss qua sample path cũng có thể kéo generator/adapter khác hướng task loss. |
| 15 | Patient “specialness” không observable | Norm delta/gate là internal score, chưa phải bằng chứng bệnh nhân bất thường hay cần adaptation. |

## 3. Nguyên tắc thiết kế lại

1. **Base phải là semantic object rõ ràng.** Mỗi layer có `P_base[l,m,D]` trực
   tiếp trong backbone embedding space, không đặt semantic base sau một decoder
   `dp -> D` có bias lẫn với generator. `M*D*L` vẫn rất nhỏ so với backbone.
2. **Delta là adaptation riêng.** Delta không làm proxy class; DA-VPT metric
   losses tối ưu base prompt. Delta chỉ được phép thay đổi base khi evidence từ
   bệnh nhân đủ mạnh. Với control residual không gate, có thể thêm một scalar
   `rho_l` learnable riêng theo layer; các thiết kế đã có gate hoặc GRU không cần
   thêm scale này.
3. **M prompt phải có M context riêng.** Không nén cả MRI thành một vector rồi
   hy vọng linear tách semantic role cho prompt.
4. **Context source và fusion phải causal/aligned.** Bắt đầu pre bus; post bus
   chỉ thêm sau khi có projector riêng và ablation rõ ràng.
5. **Mọi update phải đo được.** Báo cáo norm/update gate theo patient/layer/prompt
   và đánh giá whether dynamic path thật sự được dùng.

## 4. Kiến trúc đề xuất: Semantic Base + Prompt-wise Cross-Attentive Delta

### 4.1 Static semantic base

Mỗi layer có base prompt trực tiếp:

$$
B_l=[b_{l,1},...,b_{l,M}]\in\mathbb{R}^{M\times D}.
$$

`B_l` là VPT-Deep static backbone. DA-VPT proxy tại layer `l` là query-projected
version của `B_l`; hai metric losses pull base về patch cùng class và CLS cùng
class. Nó sống mãi với layer trong suốt train/inference, đúng vai trò xương sống
semantic; không lẫn với generator bias hoặc patient-specific delta.

Nên khởi đầu với `M=C=5` để semantic mapping đơn giản một prompt/KL grade,
hoặc test `M=3` như ablation riêng. Không vừa đổi M vừa đổi generator.

### 4.2 Prompt-wise context extraction

Lấy patch bottleneck pre bus `H_l^{pre}\in\mathbb{R}^{N\times dp}`. Thay one
attention pool bằng cross-attention nhỏ, trong đó từng base prompt là query:

$$
q_{l,m}=W_Q b_{l,m},\quad K_l=W_K H_l^{pre},\quad V_l=W_V H_l^{pre},
$$
$$
c_{l,m}=\operatorname{softmax}(q_{l,m}K_l^T/\sqrt r)V_l.
$$

Vậy có M context vectors, mỗi prompt có thể attend tới pattern MRI khác nhau.
`r=32` hoặc 64 là đủ để bắt đầu; chi phí `O(MNr)` với M=3/5, N=1000 là nhỏ so
với self-attention backbone. Attention weights còn là diagnostic trực tiếp cho
prompt diversity, không phải chỉ một pooled score.

### 4.3 Delta và gate theo prompt

Sinh candidate delta riêng:

$$
d_{l,m}=W_D\,[\mathrm{LN}(c_{l,m});\mathrm{LN}(b_{l,m})]\in\mathbb{R}^{dp},
\qquad
\Delta_{l,m}=U_\Delta d_{l,m}\in\mathbb{R}^{D}.
$$

$$
g_{l,m}=\sigma(\mathrm{MLP}([b_{l,m},c_{l,m},s_l])),
\qquad
P_{l,m}=b_{l,m}+g_{l,m}\,\Delta_{l,m}.
$$

`s_l` có thể là global summary nhỏ nếu cần, nhưng gate phải thấy context prompt
riêng. Gate cần được regularize/ramp để delta không nuốt base; ví dụ penalty
nhỏ trên tỉ lệ `||g*Delta||/(||b||+epsilon)`, không ép mọi bệnh nhân về zero.

Nếu cần control residual không gate, thay riêng công thức bằng
`P_{l,m}=b_{l,m}+rho_l*Delta_{l,m}`, với `rho_l` learnable theo layer và khởi tạo
hiệu dụng khoảng `.02--.05`. Không dùng `rho_l` đồng thời với `g_{l,m}`, group
gate hoặc GRU update vì chúng đã kiểm soát magnitude.

#### Quy tắc chính xác cho `rho_l` trong residual control

`rho_l` chỉ xuất hiện ở residual **không gate** (Run 1–2 và Pipeline A):

```text
d_l,m  → [U_delta: dp → D] → Delta_l,m
                                  ↓
                         [multiply by rho_l]
                                  ↓
B_l,m ─────────────────────────→ [Add]
                                  ↓
                         P_l,m = B_l,m + rho_l Delta_l,m
```

`rho_l` là đúng một scalar cho layer `l`, dùng chung cho toàn bộ `M` prompt và
mọi bệnh nhân. Nó là layer calibration, không phải một hàm đọc context và cũng
không phải điểm đo patient-specialness. Tham số hóa được chốt là:

```text
theta_rho_l (trainable scalar)
  → rho_l = rho_max * sigmoid(theta_rho_l)
```

Khởi tạo `rho_l` ở khoảng `.02--.05` với `rho_max=1`; không khởi tạo bằng 0.
`U_delta` ở Run 1–2 là frozen copy của pre-adapter up-projection, còn
`theta_rho_l`, cross-attention và candidate generator được train. Vì vậy rho
đo lượng residual mà layer cần, không bị lẫn với việc học một decoder mới.

Gradient đi theo `loss → P_l,m → rho_l`. Task loss luôn có thể cập nhật rho.
ML loss chỉ cập nhật rho nếu sample path của ML loss dùng prompt động; proxy
chỉ xây từ base `B_l` thì không truyền ML gradient về rho.

Khi chuyển sang run có `g`, group gate, `z` hoặc GRU-inspired update, bỏ hẳn
`rho_l`; không viết `g*rho_l*Delta`. Khi mở decoder ở sharing/private ablation,
chỉ freeze `rho_l` nếu winner trước đó là Run 1 hoặc 2; nếu winner có gate thì
không tồn tại rho để freeze.

Đây có tinh thần GRU: base là semantic anchor, candidate đến từ context, gate
quyết định mức update. Chỉ giữ reset/update logic trong từng layer.

Diễn giải chính xác hơn: old information là `B_l`/`b_l`, new information là
patient context `c_l` và candidate `Delta_l`. Reset gate chỉ làm giảm hoặc giữ
ảnh hưởng của `b_l` trong candidate branch; nó không làm mất trực tiếp base khỏi
prompt. Update gate `z_l` điều khiển lượng `Delta_l` được cộng vào base. Vì
`B_l + z_l*Delta_l = (1-z_l)*B_l + z_l*(B_l+Delta_l)`, update gate có semantics
gần GRU chuẩn dưới dạng residual interpolation. Tuy nhiên không có hidden state
truyền qua layer, nên đây là **GRU-inspired gated residual**, không phải GRU cell
đầy đủ.

### 4.4 Fusion post bus: chỉ là residual được căn chỉnh

Pre bus là baseline. Nếu thử post bus, không concatenate raw dp vectors hay
chia 50/50. Dùng projector riêng:

$$
z^{pre}=\phi_{pre}(c^{pre}),\qquad z^{post}=\phi_{post}(c^{post}),
$$
$$
d=d_{pre}+\gamma_{l,m}d_{post},\qquad
P=B+\mathrm{Gate}*U_\Delta d.
$$

`phi_pre/phi_post` gồm LayerNorm + learned projection sang common dimension.
`gamma_{l,m}` là per-prompt gate được init ưu tiên pre. Báo cáo gate và đánh dấu
rõ post signal là delayed. Post chỉ đáng giữ nếu thắng pre-only theo test rule
đã chốt; không có lý do mặc định xem two buses là tốt hơn one bus.

### 4.5 Share up/no-share up

Thiết kế đề xuất đưa `B` và `P` trực tiếp vào D-space, nên base prompt không
cần `up`. Khi đó câu hỏi sharing được thu hẹp đúng bản chất: **decoder của delta
có nên tie với adapter decoder không?**

So sánh công bằng có thể làm sau stage static-base. Các run context đầu giữ
`U_\Delta` là frozen copy; chỉ run residual không gate mới học `rho_l`. Khi kiểm
tra sharing, giữ nguyên update form đã thắng:

- train static base + adapter đến checkpoint stage 1;
- shared: delta decoder tie với adapter up;
- private: tạo private decoder bằng bản sao chính xác của cùng adapter up,
  rồi cho train; cùng init, cùng scale, cùng optimizer group;
- optional frozen-copy control để tách capacity trainable khỏi tying.

Như vậy không còn confound Xavier-vs-zero hoặc random private prompt lúc đầu.
Nếu update form thắng là residual không gate, freeze `rho_l` khi mở decoder để
tránh scale ambiguity; nếu thắng là gate/GRU thì không có rho để freeze.

## 5. Có cần cộng không? Cross-attention là lựa chọn khả thi

Cross-attention là phù hợp nhất để thay one-vector pool: base prompt query trực
tiếp patch bus key/value. Nhưng output cross-attention vẫn cần cách kết hợp với
semantic base. Ba lựa chọn:

| Cách | Công thức ý tưởng | Ưu/nhược |
|---|---|---|
| Residual gated | `P=B+g*U_delta(d)` | giữ semantic identity, diễn giải update rõ; đây là default đề xuất. |
| GRU interpolation | `P=(1-z)B+z*Candidate(B,c)` | gate học replace vs preserve; nhiều tham số hơn nhưng không cần thêm rho. |
| Replace hoàn toàn | `P=CrossAttn(B,H)` | linh hoạt nhưng rất dễ làm mất semantic base và biến prompt thành patient feature token; không phù hợp làm default DA-VPT. |

Cross-attention không phải miễn phí: thêm Q/K/V/projector, có nguy cơ overfit với
5,698 train volumes; attention có thể collapse về cùng vùng cho mọi prompt;
pre bus chỉ dp nhỏ nên key/value có thể thiếu chi tiết; và post bus vẫn có vấn đề
causal delay. Vì vậy nó nên được kiểm chứng như một thay đổi duy nhất trên
pre-only static baseline, không gộp với dual bus hoặc new loss cùng lúc.

## 6. Đo “bệnh nhân đặc biệt” như thế nào?

Không được coi gate lớn là ground truth patient specialness. Cần tách ba loại
đại lượng:

1. **Adaptation magnitude nội bộ:** `r_{l,m}=||g*U_delta(d)||/(||B||+epsilon)`, phân bố
   theo layer/prompt/patient; norm delta, gate, cosine `P`--`B`.
2. **Novelty feature-space:** khoảng cách Mahalanobis/kNN của frozen CLS hoặc
   normalized pre-context với distribution train. Có thể báo theo predicted-class
   prototype, nhưng phải tránh dùng test label.
3. **Predictive need:** disagreement static-vs-dynamic, entropy/margin,
   calibration và correctness theo nhóm quantile novelty/update. Đây mới kiểm
   tra dynamic prompt có giúp các ca khó hay chỉ thay đổi mọi ca như nhau.

Một architecture tốt cần cho thấy: update không collapse, prompt khác nhau attend
khác nhau, và gain (nếu có) tập trung/có tương quan hợp lý với novelty hoặc
uncertainty, thay vì chỉ gate lớn ngẫu nhiên.

## 7. Protocol thí nghiệm lại từ đầu

### Phase A — xác lập static semantic VPT (đã hoàn tất)

Không chạy lại Phase A trong budget context. Dùng static semantic DA-VPT winner
đã chốt làm `S`; backbone, adapter, loss, M và pool/layer settings của `S` là
bất biến cho các run context.

Không thêm run mới cho no-prompt/raw/static trong kế hoạch 15 run; các mốc đó
đã thuộc Phase A riêng.

### Phase B — context extraction, một biến mỗi lần

Giữ nguyên best static semantic base từ Phase A:

1. pre mean/attention pool one-vector + residual scale-only `rho_l U_delta(d)`;
2. prompt-wise cross-attention + cùng learnable `rho_l`, no gate;
3. prompt-wise cross-attention + per-prompt gate trên `U_delta(d)`;
4. nếu cần, per-channel gate trên cùng candidate delta.

Mỗi run log attention entropy/diversity, pairwise prompt cosine, delta/base ratio,
`rho_l` chỉ ở run residual scale-only, gate distribution, gradient norm task/ML
tới base và delta.
Các run dùng cùng protocol/seed hiện hành; sau mỗi wave áp dụng test rule đã
chốt để chọn cấu hình tiếp theo.

### Phase C — sharing và fusion

Sau khi B chứng minh dynamic pre context có ích:

1. fair shared vs copied-private vs frozen-copy decoder;
2. pre-only vs aligned pre+post residual; không thêm more than one post gate
   design trong cùng wave;
3. optional GRU interpolation nếu residual gate đã chứng minh update magnitude
   là bottleneck.

### Evaluation và guardrails

- mọi run dùng cùng protocol/seed và cùng checkpoint rule;
- áp dụng test rule đã chốt để chọn cấu hình, không đổi rule giữa các wave;
- test exactly theo protocol đã định, không test-oracle giữa nhiều checkpoint;
- report Accuracy, QWK, MAE, macro F1/AUC, calibration, per-class recall và
  paired prediction comparison;
- inspect full dynamic diagnostics, không chỉ metric cuối;
- không thay sampler, augmentation, batch, loss và architecture trong cùng
  ablation.

## 8. Quyết định kiến trúc ban đầu đề xuất

Nếu phải chọn một architecture để bắt đầu lại hôm nay:

1. semantic base `B[l,m,D]` trực tiếp, static VPT-Deep + DA-VPT ML;
2. chỉ pre/channel bus; `W_gen` không bias;
3. M prompt-wise low-rank cross-attention từ `B` vào pre patch-bus;
4. candidate delta D-space, rồi per-prompt gated residual vào B; residual
   scale-only `rho_l` chỉ là control riêng;
5. post bus và shared decoder để ở phase sau; baseline chỉ giữ update theo từng
   layer;
6. đánh giá gate/update/novelty như first-class artifacts.

Nó bảo toàn đúng ý tưởng: base prompt là xương sống semantic được DA-VPT guide;
generator không thay thế base, mà tạo adaptive correction có mức độ và bằng
chứng có thể quan sát.

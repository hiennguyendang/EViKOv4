# Kế hoạch 14 run: Context-Aware VPT sau khi đã chốt Phase A DA-VPT

> Phase A (no prompt / static VPT / semantic DA-VPT) đã được làm riêng nên
> không lặp lại. `S` bên dưới là đúng static semantic DA-VPT winner đã được
> chốt trước: cùng backbone, adapter, loss, M, ML layer/pool,
> beta/lambda, checkpoint rule, data và training protocol.
>
> Mục tiêu 14 run này chỉ là trả lời: context nên được rút thế nào, delta nên
> update base đến mức nào, có ích gì từ post bus, decoder delta có nên share
> với adapter hay không, và gradient side effect nào đang chi phối kết quả.

## 1. Graph chung bất biến cho mọi run context

Base prompt của `S` được giữ ở embedding dimension của backbone:

$$
B_l\in\mathbb{R}^{M\times D}.
$$

`B_l` vẫn là semantic proxy cho hai DA-VPT ML losses. Generator không có bias
và chỉ sinh candidate bottleneck delta `d_{l,m}\in\mathbb{R}^{dp}`. Một decoder
`U_\Delta:dp\rightarrow D` biến nó thành delta D-space:

$$
\Delta_{l,m}=U_\Delta d_{l,m}.
$$

Trong run 1–2, residual không gate dùng thêm đúng một scalar `rho_l` learnable
riêng cho từng layer, shared qua mọi prompt và bệnh nhân của layer đó. Dùng
`rho_l = rho_max * sigmoid(theta_rho_l)`, với `rho_max=1` và khởi tạo hiệu dụng
khoảng `.02--.05`, không khởi tạo bằng 0:

$$
P_{l,m}=B_{l,m}+\rho_l\Delta_{l,m}.
$$

`rho_l` nằm sau `U_Δ` (đã biến delta về D-space) và ngay trước phép cộng với
`B_l`. Trong Run 1–2, `U_Δ` là frozen copy của pre-adapter up-projection; chỉ
`theta_rho_l`, cross-attention và candidate generator học. Task loss luôn truyền
gradient về `rho_l`; ML loss chỉ truyền về rho nếu sample path của ML loss dùng
prompt động thay vì proxy base tĩnh.

Các run đã có per-prompt/group gate hoặc GRU không dùng `rho_l`; gate/update của
chúng là cơ chế scale duy nhất. Trừ hai run decoder (§4), `U_Δ` là bản sao của
pre-adapter up-projection sau Phase A và **frozen**. Base không đi qua `U_Δ`.

Với prompt-wise cross-attention (CA), base prompt là query, pre/post patch bus
là key/value. K/V/Q dùng latent dimension `r=dp` ở wave đầu để giới hạn capacity.
Mỗi prompt có context riêng, không còn pool toàn bộ MRI về một vector chung.

Mọi run dùng cùng protocol/seed hiện hành của dự án. Sau mỗi wave, chọn theo
test rule do người dùng đã chốt; tie-break là complexity thấp hơn.

## 2. Wave 1 — pool và mức update (run 1–5)

| Run | Context/update duy nhất khác `S` | Câu hỏi |
|---:|---|---|
| 1 | **Global attention pool cũ**, một context `dp`; residual `P=B+rho_l Delta`, không gate | Control: one-vector bottleneck có đủ không khi mỗi layer tự học mức update? |
| 2 | **Prompt-wise pre CA**, residual `P=B+rho_l Delta`, không gate | Chỉ đổi pool thành M context riêng có giúp không? |
| 3 | Prompt-wise pre CA + **per-prompt scalar gate** `g_{l,m}` | Delta có nên được scale riêng theo prompt/bệnh nhân? Đây là default candidate. |
| 4 | Run 3 nhưng **group gate**: 8 groups/prompt broadcast lên D | Vector gate có ích hơn scalar mà chưa quá tự do không? |
| 5 | Prompt-wise pre CA + **GRU-inspired gated candidate theo từng layer** | Reset/update ideas của GRU có hơn gated residual không? |

Run 5 chỉ dùng hai ý GRU tại chính layer đó: reset gate điều tiết base
information khi tạo candidate, rồi update
gate điều tiết candidate correction cộng vào base:

$$
b= W_B\mathrm{LN}(B),\quad r=\sigma(W_r[b;c]),\quad z=\sigma(W_z[b;c]),
$$
$$
d=\tanh(W_d[r*b;c]),\quad P=B+z*U_\Delta d.
$$

Trong công thức này `z` có shape `(M × 1)`, được broadcast thành `(M × D)` rồi
nhân từng phần tử với `U_\Delta d` có shape `(M × D)`. Đây không phải dot product:
mỗi prompt giữ nguyên vector delta D-dimensional và chỉ được scale đồng đều.
`z` là scalar theo prompt ở bản đầu, có thể nâng thành group-vector nếu run 4
cho thấy cần capacity. Bias `z` khởi tạo âm nhẹ (ví dụ gate gần 0.1, không phải
0) để base giữ vai trò chính mà candidate vẫn nhận gradient. Nó giữ logic GRU
nhưng không giả định context/semantic của block l và l+1 là cùng một state
space.

Vì vậy Run 5 là **GRU-inspired gated residual**: `r` điều tiết lượng base latent
đi vào candidate, còn `z` điều tiết lượng correction mới được cộng vào base.
Không có hidden state truyền giữa layer; không gọi đây là GRU cell đầy đủ.

**Decision W1.** Chọn một update form từ run 1–5 theo test rule. Run 3 là
default nếu các chênh không rõ: nó là thiết kế ít capacity nhất có patient- và
prompt-specific adaptation.

## 3. Wave 2 — nguồn context/fusion (run 6–7)

Hai run này dùng đúng update form thắng W1 và cùng decoder frozen-copy.

| Run | Nguồn context | Câu hỏi |
|---:|---|---|
| 6 | **Post bus only**, prompt-wise CA | Post/spatial history tự nó có signal hữu ích không, dù delayed? |
| 7 | **Pre + post aligned residual fusion** | Post có bổ sung gì ngoài pre không? |

Run 7 không concatenate raw pre/post rồi dùng scalar 50/50. Mỗi source có
LayerNorm + projector riêng trước CA/candidate delta, sau đó:

$$
\Delta=\Delta_{pre}+\gamma_{l,m}*\Delta_{post},\qquad
P=B+\mathrm{Gate}*\Delta.
$$

`gamma` là per-prompt gate init ưu tiên pre. Nếu run 7 không vượt pre-only W1,
post bus dừng ở đây; không thêm full dualbus/gate phức tạp.

## 4. Wave 3 — decoder delta: sharing được kiểm tra công bằng (run 8–9)

Hai run dùng prompt-wise pre CA và update form thắng W1; mọi trọng số đầu run
đều lấy từ cùng static Phase-A checkpoint.

| Run | `U_Δ` | Ý nghĩa |
|---:|---|---|
| 8 | **Tied/shared** với pre-adapter up-projection | Sharing thật: gradient adapter và delta cùng cập nhật một decoder. |
| 9 | **Private trainable copy** của cùng pre-adapter up-projection | Cùng giá trị init/same optimizer setup, chỉ bỏ tying. |

Run pre-only W1 dùng `U_Δ` frozen copy, nên bộ ba `frozen copy` / `tied shared`
/ `private trainable copy` là ablation rõ ràng. Nếu W1 chọn run 1 hoặc 2, giữ
`rho_l` cố định khi chạy 8–9 để tránh scale ambiguity; nếu W1 chọn run có gate
hoặc GRU thì không có rho để freeze. Bộ ba này loại confound zero-init vs
Xavier-init của thiết kế cũ.

**Decision W3.** Chọn decoder theo test rule dưới architecture pre-only. Không
được chọn decoder theo kết quả fusion nếu run 7 chưa chứng minh post hữu ích.

## 5. Wave 4 — “có bắt buộc cộng không?” (run 10)

| Run | Update | Câu hỏi |
|---:|---|---|
| 10 | Prompt-wise pre CA, **interpolation/replacement**: `P=(1-z)*B + z*Candidate(B,c)` | Candidate cross-attention có nên thay base thay vì chỉ sửa residual? |

Run 10 dùng decoder thắng W3 và gate cùng capacity với W1 winner. Nó là một
control có chủ đích: nếu không vượt anchored residual, semantic base nên được
giữ làm anchor thay vì bị replace. Không đưa pure `P=Candidate` vào budget này,
vì nó không còn kiểm tra đúng giả thuyết semantic DA-VPT base.

## 6. Wave 5 — diagnostic side effects (run 11–14)

Sau run 1–10, khóa architecture `C*` theo các decision W1/W3 và source
pre-only/fusion đã định. Bốn run dưới chỉ thay một route của `C*`; không đổi
base prompt semantic, task/ML weights, data hoặc protocol.

| Run | Thay đổi duy nhất trên `C*` | Insight cần lấy |
|---:|---|---|
| 11 | **Local pre adapter only**: CA nhìn `a_pre,l`, không nhìn dense pre history | Dense channel bus có giá trị hơn local current-block feature không? |
| 12 | `stopgrad(H_pre -> generator)` | Gradient feedback bus -> generator -> MHSA có giúp hay làm nhiễu adapter? Forward context giữ nguyên, chỉ cắt gradient route đó. |
| 13 | Detach ML sample feature trước Proxy-Anchor; proxy base `B` vẫn nhận ML | ML sample-path gradient vào generator/adapter có lợi hay có conflict với task loss? |
| 14 | **Optional khi còn budget:** full legacy two-bus generator bridge (hai attention pool + scalar fusion + base qua shared up) | New graph có vượt kiến trúc cũ end-to-end theo đúng protocol không? Đây là bridge audit, không dùng để quy main effect. |

Nếu thời gian server không đủ, **bỏ run 14 trước**. Run 11–13 tách được ba câu
hỏi cơ chế quan trọng hơn; run 14 chỉ có giá trị đối chiếu end-to-end với graph
cũ vốn thay đổi nhiều thành phần cùng lúc.

## 7. Artifact bắt buộc cho mọi run

Ngoài metric classification và các checkpoint artifacts,
mỗi run context cần lưu:

- norm `B`, norm update (`rho_l Δ` ở run 1–2, `Gate*Δ` ở các run có gate), ratio
  update/base theo layer/prompt/patient;
- giá trị và gradient norm của `rho_l` chỉ ở run 1–2; rho là layer-static nên
  không diễn giải trực tiếp như patient novelty;
- phân bố gate; group/vector gate entropy và saturation 0/1;
- cross-attention map, entropy từng prompt, pairwise similarity giữa M prompt
  attention maps và pairwise cosine giữa prompt updates;
- pre/post fusion gate `gamma`, tách theo layer/prompt;
- gradient norm task/ML tới base, context generator, decoder và adapter;
- novelty score kNN/Mahalanobis trong frozen/pre-context space, static-vs-dynamic
  prediction disagreement, entropy/margin và calibration theo novelty quantile;
- command/source/config hashes để guarantee các diagnostic chỉ khác đúng route
  đã khai báo.

## 8. Cách đọc kết quả

- Run 1 vs 2: effect của one-vector pool so với prompt-wise CA.
- Run 2 vs 3: lợi ích của adaptation magnitude gate so với residual scale-only.
- Run 3 vs 4: scalar và group-vector gate; nếu group gate chỉ tăng train metric
  hoặc gate saturation mà không cải thiện theo test rule, chọn scalar.
- Run 3 vs 5: residual gate trực tiếp so với GRU-inspired reset-plus-update
  candidate trong cùng layer.
- Pre-only W1 vs 6/7: post bus có signal thực hay chỉ thêm stale/misaligned noise.
- Frozen-copy baseline vs 8/9: effect tying decoder được tách khỏi init/capacity.
- W1 winner vs 10: base semantic prompt cần residual anchor hay có thể replace.
- Run 11: dense history so với local pre feature.
- Run 12: effect của feedback gradient qua generator.
- Run 13: effect của ML sample-path gradient lên dynamic context branch.
- Run 14 (nếu chạy): bridge end-to-end với generator hai bus cũ, không dùng để
  suy main effect riêng lẻ.

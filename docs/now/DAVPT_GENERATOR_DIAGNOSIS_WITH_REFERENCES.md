# DA-VPT và context prompt generator — chẩn đoán có phân cấp bằng chứng

> Snapshot: 2026-07-28 UTC, server `hungph`.  
> Mục tiêu của tài liệu là tách rõ ba loại phát biểu: điều paper thật sự claim,
> điều đo được từ code/checkpoint của dự án, và giả thuyết cần ablation. Không
> dùng citation để biến một suy luận riêng thành kết luận đã được paper chứng minh.

## 1. Quy ước bằng chứng

- **[PAPER]**: tác giả paper phát biểu hoặc thí nghiệm trực tiếp.
- **[CODE]**: suy ra chính xác từ graph/công thức trong source hiện tại.
- **[MEASURED]**: đo từ data, log hoặc checkpoint của dự án.
- **[INFERENCE]**: giải thích hợp lý từ [CODE]+[MEASURED], nhưng phải chạy
  ablation mới xác nhận quan hệ nhân quả.

Kết luận ngắn nhất:

1. DA-VPT của dự án **chưa phải reproduction sát paper**. Khác biệt lớn gồm
   batch 8 thay vì 32, 30 thay vì 100 epoch, không có 10 warm-up epoch, đồng
   train DenseTransformer adapters thay vì chủ yếu prompt+head, focal/ordinal
   thay CE, `M=C=5` thay regime chính `M << C`, và không có supplemental
   unguided prompts cho bài toán ít lớp.
2. `beta=lambda=0.05` quá mạnh theo scale thực đo của implementation, và chính
   DA-VPT supplement cũng cảnh báo hai hệ số này nhạy theo backbone/task.
3. Raw VPT tự nó đã gây giảm Accuracy trên v4; vì vậy chưa thể quy toàn bộ tác
   hại cho ML loss.
4. Generator hiện có graph context-aware nhưng checkpoint cho thấy dynamic
   context gần như tắt; prompt chủ yếu là static anchor. Đây là phát hiện riêng
   của dự án, không phải claim từ paper.

---

## 2. DA-VPT paper thật sự làm gì?

Nguồn chính là Ren et al., **DA-VPT: Semantic-Guided Visual Prompt Tuning for
Vision Transformers**, CVPR 2025, trang 4353–4363 [R1], và supplemental [R2].

### 2.1 Công thức và mục đích

**[PAPER]** DA-VPT dùng VPT-Deep: mỗi block có prompt riêng, prompt được nối với
CLS/image tokens, output prompt không truyền sang block kế tiếp. Tác giả dùng
hai metric-learning terms:

\[
L=L_{CE}+\beta L_{ML}(X,P)+\lambda L_{ML}(P,x_{cls}).
\]

`L_ML(X,P)` kéo visual token gần prompt được gán cùng class và đẩy xa prompt/
sample khác class; `L_ML(P,CLS)` căn CLS với prompt liên quan. Họ dùng
Proxy-Anchor/smoothed NCA và projected prompt query làm proxy [R1, Sec. 3.2].

**[PAPER]** Visual samples lấy từ representation ngay sau MHSA; paper gọi đây
là saliency aggregation thay vì materialize attention map [R1, Sec. 3.3].
Vậy việc dùng post-MHSA image tokens trong code là phù hợp ý chính của paper.

### 2.2 Layer guidance

**[PAPER]** Figure 4(a) và Sec. 5.3.2 cho thấy single-layer guidance thường tốt
nhất ở final layer trên supervised ViT-B; multi-layer guidance từ một block đến
block cuối phụ thuộc mạnh vào loại pretraining. Tác giả nói rõ impact thay đổi
đáng kể giữa supervised, MAE và MoCo-v3. Vì vậy `last1` có ref; `deep-quarter`
không phải một default phổ quát do paper quy định.

### 2.3 Mapping class-prompt

**[PAPER]** Regime chính đặt `M << C`, mean-pool CLS theo từng class để có
`C` class representations, k-means chúng thành `M` clusters và cập nhật mapping
mỗi epoch [R1, Sec. 3.4].

**[CODE]** Dự án đặt `M=C=5`. Trong nhánh này `update_prompt_mapping` dùng
identity assignment khi số prompt bằng số class. K-means không còn nén semantic
classes; mỗi prompt cố định tương ứng một KL grade.

**[PAPER]** Với bài toán rất ít class, supplemental khuyến nghị thêm một số
prompt thường không gán class và không metric-guided để giữ transfer capacity
[R2, App. A.3 và F]. Dự án chỉ có năm guided prompts và không có supplemental
unguided prompts. Đây là một khác biệt reproduction đáng kể.

### 2.4 Protocol paper và protocol dự án

| Trục | DA-VPT paper [R1,R2] | Dự án hiện tại | Ý nghĩa |
|---|---|---|---|
| Main task loss | Cross-entropy | focal hoặc ordinal variants | đổi gradient nền |
| Physical batch | 32 | 8 | giảm class-positive coverage |
| Warm-up | 10 epoch | không tái hiện 10-epoch DA-VPT warm-up | ML tác động sớm hơn |
| Horizon | 100 epoch ViT-B | 30 epoch | khác optimization budget |
| Trainable base VPT | prompt + linear head | prompt + dense adapters + head | ML có thể kéo adapter |
| DA-VPT+ | thêm selected K/V bias | không tái hiện đúng bias-tuning recipe | thiếu component paper có lợi |
| Prompt regime | search 5/10/20/40; chính `M << C` | `M=C=5` | clustering suy biến |
| Limited classes | thêm unguided prompts | không có | transfer capacity thấp hơn |
| Guidance layer | search theo backbone | last1/deep-quarter theo run | cần tune riêng 3DINO/ViT-B |

Vì các khác biệt này, tên khoa học chính xác cho run hiện tại là **DA-VPT-inspired
metric-guided VPT trên DenseTransformer**, không phải reproduction hoàn chỉnh
của kết quả CVPR 2025.

---

## 3. Vì sao DA-VPT hiện có thể gây hại?

### 3.1 Hệ số ML: có cả ref và số đo trực tiếp

**[PAPER]** Supplemental DA-VPT ghi rõ performance phụ thuộc đáng kể vào tỷ lệ
`beta` và `lambda`, và phải tune cẩn thận cho từng cặp backbone/downstream task
[R2, App. F]. Figure 6 supplemental tiếp tục cho thấy optimum thay đổi giữa
supervised ViT, MAE và MoCo-v3.

**[MEASURED]** Với `beta=lambda=0.05`, ba batch thật từ checkpoint `v3_davpt`:

| Batch | Lớp có mặt | task focal | weighted patch ML | weighted CLS ML | ML/task |
|---|---|---:|---:|---:|---:|
| 1 | {0,2} | 0.1407 | 0.6206 | 0.2087 | 5.89 |
| 2 | {0,1,2,3,4} | 0.2985 | 0.7066 | 0.2608 | 3.24 |
| 3 | {0,1,2} | 0.5209 | 0.6974 | 0.2798 | 1.88 |

Một backward diagnostic độc lập:

```text
task = 0.07855
ML   = 0.76855
ML/task scalar = 9.78
prompt gradient norm: ML/task = 0.8321/0.3060 = 2.72
```

**[INFERENCE]** `0.05` nhỏ về hệ số nhưng không nhỏ theo loss/gradient scale.
Nếu gần tuyến tính, `0.02` vẫn cho ML/task trung bình khoảng 1.16 trong phép đo
ba batch. Dải `beta=0.002–0.005`, `lambda=0.005–0.01` chỉ là điểm bắt đầu hợp
lý để sweep, không phải optimum được paper chứng minh.

GradNorm [R6] là ref cho nguyên tắc balance auxiliary objectives bằng gradient
magnitude thay vì tin vào hệ số scalar; nó không phải thành phần DA-VPT gốc.

### 3.2 Batch thiếu class: công thức paper xác nhận dependence, xác suất là số dự án

**[PAPER]** Proxy-Anchor positive set chỉ chứa proxy có same-class data trong
minibatch; negative term dùng complement set [R1, Eq. 4]. Vậy composition của
minibatch thực sự là một phần của loss, không chỉ vấn đề tốc độ.

**[MEASURED]** Train split 5,698 MRI có KL4 chỉ 2.93%. Với iid batch 8:

| KL | Tỷ lệ train | P(vắng trong B8) |
|---:|---:|---:|
| 0 | 39.75% | 1.7% |
| 1 | 18.18% | 20.1% |
| 2 | 26.22% | 8.8% |
| 3 | 12.92% | 33.1% |
| 4 | 2.93% | 78.8% |

Chỉ khoảng 7.7% batch B8 chứa đủ năm lớp. Paper dùng B32; ngay B32 của data
này KL4 vẫn vắng khoảng 38.6% batch.

**[CODE]** Khi proxy không có positive sample, code bỏ positive term cho proxy
đó nhưng vẫn giữ negative term. Vì vậy rare proxy thường xuyên nhận push-away
mà không nhận pull-toward trong cùng batch.

**[INFERENCE]** Đây có thể làm KL4 proxy/noisy class geometry kém ổn định.
Quan hệ nhân quả cần balanced-batch hoặc class-balanced memory ablation.

Cross-Batch Memory [R5] là ref cho việc mini-batch giới hạn mining trong deep
metric learning và dùng embedding từ batch trước để mở rộng set. Nó hỗ trợ đề
xuất XBM của dự án, nhưng XBM không phải DA-VPT nguyên bản.

### 3.3 Token pool: paper-compatible nhưng không chắc phù hợp MRI-volume label

**[CODE]** `ml_pool=tokens` reshape khoảng 1,000 patch tokens/MRI thành samples
và lặp KL volume label cho mọi token.

**[PAPER]** Paper cũng metric-guide visual tokens sau MHSA bằng image-level class
label [R1, Sec. 3.2–3.3]. Vì vậy không được gọi đây là bug reproduction.

**[INFERENCE]** Với MRI, nhiều patch không chứa cartilage/meniscus/BML hoặc vùng
quyết định grade. Việc tất cả patch mang cùng supervision có thể tạo false
positive semantic constraints. `ml_pool=mean` trong dự án chuyển về một
patient-level patch representation; đây là domain adaptation riêng cần test,
không phải “sửa về đúng paper”.

### 3.4 Joint optimization với adapter là khác biệt lớn nhất

**[PAPER]** Mô tả VPT cơ bản nói chỉ visual prompts và linear head được update;
DA-VPT+ mở thêm selected K/V biases [R1, Sec. 3.1 và 3.5].

**[CODE]** Run dự án cùng lúc train prompt, channel/spatial dense adapters,
dense weights và head. ML feature samples phụ thuộc token path, nên ML gradient
có thể đi vào adapter parameters.

**[INFERENCE]** Negative transfer/gradient conflict giữa task loss và ML loss là
một giải thích mạnh cho DA-VPT làm hại DenseTransformer. Cần một run detach ML
sample path hoặc stage-2 frozen-adapter để xác nhận. Không có paper nào đã chứng
minh riêng hiện tượng này cho architecture của dự án.

### 3.5 Raw prompt injection tự thân đã có cost

**[MEASURED]** Trên cùng nhánh v4 3DINO:

| Variant | Accuracy | QWK |
|---|---:|---:|
| Dense baseline | 66.14 | 82.80 |
| Raw VPT, không ML | 64.91 | 82.13 |
| Raw VPT + ML | 64.98 | 82.83 |

ML hơi phục hồi QWK; drop Accuracy đã xuất hiện trước ML. Trên v3 chưa có exact
raw-VPT-no-ML control cùng harness, nên không thể quy `v3_davpt` giảm hoàn toàn
cho ML.

VPT gốc [R3] chứng minh prompts có thể hiệu quả, nhưng không claim mọi domain,
prompt length, initialization và pretraining đều có lợi. “Revisiting the Power
of Prompt for Visual Tuning” [R7] báo cáo sensitivity với initialization,
prompt length và self-supervised pretraining; ref này chỉ hỗ trợ việc phải tune,
không giải thích riêng kết quả KOA-MRI.

---

## 4. Context prompt generator: paper nào support và phần nào là phát hiện riêng?

Generator của dự án không lấy nguyên mẫu từ DA-VPT. Nó là thiết kế nội bộ:

\[
c_l=Pool(Bus_l),\quad
\Delta P_l=W_l(c_l),\quad
P_l=U(P_{base,l}+\Delta P_l).
\]

Prompt được concat sau Norm1, trước MHSA, rồi bỏ sau MHSA.

### 4.1 Dynamic branch gần như tắt

**[MEASURED]** Checkpoint audit:

- median `||W_gen(ctx)|| / ||P_base+bias||` chỉ khoảng 0.2–0.45% ở phần lớn
  share/noshare variants;
- dual gate mean 0.5046, std 0.0068, gần cố định 50/50;
- prebus shared gần baseline, postbus shared giảm mạnh.

**[INFERENCE]** Model hành xử gần static VPT hơn context-aware VPT. Không có
paper nào claim con số này; đây là diagnosis riêng từ checkpoint.

### 4.2 `P_base` và generator bias không identifiable

**[CODE]** Với Linear có bias:

\[
P_l=U(P_{base,l}+W_lc_l+b_l).
\]

`P_base,l` và `b_l` đều là hạng tĩnh. Với mọi vector `a`, phép đổi
`P_base'=P_base+a`, `b'=b-a` giữ output không đổi. Hai tham số không identifiable.

**[MEASURED]** Cosine giữa learned `P_base` và stacked generator biases khoảng
0.999999; chúng học thành hai bản sao.

Đây là chứng minh đại số và measurement của dự án, không cần/không có paper
claim. Fix tối thiểu: `W_gen(..., bias=False)` nếu giữ `P_base`.

### 4.3 Zero prompt không bảo đảm exact identity

**[CODE]** Nếu nối M zero tokens vào softmax attention, denominator đổi từ
`sum_N exp(score)` thành `sum_N exp(score)+sum_M exp(score_zero)`. Q/K/V bias còn
có thể làm zero embedding tạo K/V khác zero. Do đó zero prompt embedding không
đồng nghĩa output attention cũ được giữ nguyên.

**[INFERENCE]** Perturbation lặp qua 12/24 blocks có thể tích lũy. Cần exact
identity test để đo mức độ.

LLaMA-Adapter [R8] là ví dụ primary-source dùng **zero-initialized attention
gate** để bảo toàn pretrained knowledge, thay vì chỉ zero prompt embeddings.
Nó thuộc LLM và không trực tiếp chứng minh hiệu quả cho model này; nó support
nguyên tắc thiết kế gate, không phải kết luận nhân quả KOA-MRI.

### 4.4 Share/noshare bị confound bởi initialization

**[CODE]** Shared dùng adapter up-projection zero-init; v4 `P_base` và `W_gen`
cũng zero-init. Noshare dùng private up Xavier. Vì thế hai variant khác cả
sharing lẫn gradient availability/cold-start.

**[INFERENCE]** Không thể diễn giải chênh lệch share/noshare như main effect của
sharing. Cần cùng initialization và chỉ thay một biến.

### 4.5 Bus feedback/redundancy

**[CODE]** Adapter đã inject bus vào residual. Generator pool đúng bus đó rồi
inject lại qua MHSA:

```text
bus → adapter residual
bus → generator → prompt → MHSA → token → bus layer sau
```

**[INFERENCE]** Đây có thể là redundant route hoặc feedback loop, nhưng chưa có
ablation `stopgrad(bus→generator)`/orthogonality để chứng minh.

Postbus tại layer `l` chỉ có `post_0...post_{l-1}`, nên context stale một layer.
Pre/post latent spaces được học bởi hai adapter khác nhau; scalar dual gate gần
0.5 không tự động align hai basis.

### 4.6 Pool và bottleneck hạn chế capacity

**[CODE]** Một `Linear(dp,1)` tạo một attention distribution và một context
16-D chung cho toàn bộ M prompts. `W_gen` chỉ tạo M linear views từ cùng một
vector. Dynamic prompt delta sau up-projection nằm trong column space rank tối
đa 16 của `U`, trong khi token dim là 768/1024.

**[INFERENCE]** Một context chung có thể không đủ để các prompt chuyên biệt vào
các cấu trúc MRI khác nhau. Multi-query/per-prompt pooling là một đề xuất thiết
kế, chưa được local ablation và không phải claim của DA-VPT.

---

## 5. Vì sao kết quả ordinal/dense/prompt đổi dấu?

**[MEASURED]** Native 3DINO decision-4:

- W24 focal − W24 ordinal: `+2.08 pp Accuracy`, `−0.35 pp QWK`;
- C24 ordinal − W24 ordinal: `+1.83 pp Accuracy`, `−1.76 pp QWK`;
- C24 ordinal − C12 ordinal: `+0.55 pp Accuracy`, `−1.87 pp QWK`.

**[MEASURED]** Learned W24 dense weights vẫn gần uniform: normalized entropy
xấp xỉ 0.9998–1.0000. Weighted sum đang hành xử gần mean lịch sử hơn layer
selector.

**[INFERENCE]** Ordinal loss đổi curvature/direction của gradient; concat giữ
danh tính từng layer, weighted mean làm mờ history. Vì thế ordinal effect có
thể đổi dấu theo dense topology. Đây là interaction trong data dự án, không có
paper nào claim trước cho EViKO.

Accuracy/QWK divergence không mâu thuẫn: Accuracy chỉ đếm đúng/sai, QWK phạt
lỗi xa grade nặng hơn. AUC gần nhau nhưng Accuracy/QWK khác gợi ý phần thay đổi
có thể nằm ở calibration/decision boundaries hơn là ranking representation.

---

## 6. Bảng claim ledger

| Nhận định | Loại | Có ref trực tiếp? | Mức chắc chắn |
|---|---|---|---|
| `beta/lambda` phải tune theo backbone/task | PAPER | DA-VPT supplement [R2] | cao |
| deeper/final guidance thường tốt hơn trên supervised ViT | PAPER | DA-VPT Fig. 4a [R1] | cao trong benchmark paper, không universal |
| paper dùng B32, warm-up10, 100 epoch | PAPER | DA-VPT Table 5 [R2] | cao |
| limited-class nên thêm unguided prompts | PAPER | DA-VPT App. A.3/F [R2] | cao |
| project `0.05` làm ML loss/gradient quá lớn | MEASURED | checkpoint diagnostic | cao cho batch đã đo |
| missing class làm proxy thiếu positive nhưng vẫn có negative | CODE | công thức paper + source project | cao |
| token labels có thể là false supervision trong MRI | INFERENCE | không có ref trực tiếp đúng task | cần ablation |
| ML gradient có thể hại adapters | INFERENCE | graph cho phép; chưa causal | cần freeze/detach |
| generator dynamic branch gần như tắt | MEASURED | checkpoint audit | cao cho checkpoint đã audit |
| `P_base` và bias trùng vai trò | CODE+MEASURED | chứng minh đại số | rất cao |
| zero prompt không exact identity | CODE | softmax algebra; gate precedent [R8] | cao về cơ chế, chưa biết effect size |
| bus feedback gây hại | INFERENCE | không có ref trực tiếp | cần ablation |
| one-context/16-D rank quá nghèo | CODE+INFERENCE | rank bound chắc; effect chưa chắc | cần multi-query ablation |

---

## 7. Ablation ít nhất để đưa ra kết luận có thể publish

Giữ cùng backbone/adapter/protocol và dùng validation để chọn checkpoint:

1. `dense baseline`;
2. `raw VPT no ML`;
3. `raw VPT + ML`, log riêng task/patch/CLS và gradient norms;
4. mục 3 với patient mean-pool, low `beta/lambda`, 10-epoch ramp;
5. winner mục 4 với adapter frozen hoặc detach ML feature branch;
6. nếu thiếu class vẫn là bottleneck: class-balanced XBM 4–8 entries/class;
7. generator static-only `P_base`;
8. corrected generator: same up/init, `bias=False`, normalized context, exact
   zero-effect gate; sau đó mới thêm per-prompt/multi-query pool.

Không cần chạy full factorial ngay. Câu hỏi khoa học đầu tiên là:

```text
Prompt insertion có ích không?
Nếu có, ML guidance có thêm ích không?
Nếu không, lỗi nằm ở ML scale/batch hay gradient vào adapter?
Context generator có thắng static prompt khi mọi confound đã bỏ chưa?
```

---

## 8. References

1. **[R1]** Ren, Chen, Wang, Hua. *DA-VPT: Semantic-Guided Visual Prompt
   Tuning for Vision Transformers*. CVPR 2025, 4353–4363.
   https://openaccess.thecvf.com/content/CVPR2025/papers/Ren_DA-VPT_Semantic-Guided_Visual_Prompt_Tuning_for_Vision_Transformers_CVPR_2025_paper.pdf
2. **[R2]** DA-VPT CVPR 2025 Supplemental Material.
   https://openaccess.thecvf.com/content/CVPR2025/supplemental/Ren_DA-VPT_Semantic-Guided_Visual_CVPR_2025_supplemental.pdf
3. **[R3]** Jia et al. *Visual Prompt Tuning*. ECCV 2022.
   https://arxiv.org/abs/2203.12119
4. **[R4]** Kim et al. *Proxy Anchor Loss for Deep Metric Learning*. CVPR 2020.
   https://openaccess.thecvf.com/content_CVPR_2020/html/Kim_Proxy_Anchor_Loss_for_Deep_Metric_Learning_CVPR_2020_paper.html
5. **[R5]** Wang et al. *Cross-Batch Memory for Embedding Learning*. CVPR 2020.
   https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_Cross-Batch_Memory_for_Embedding_Learning_CVPR_2020_paper.html
6. **[R6]** Chen et al. *GradNorm: Gradient Normalization for Adaptive Loss
   Balancing in Deep Multitask Networks*. ICML 2018.
   https://proceedings.mlr.press/v80/chen18a.html
7. **[R7]** Yoo et al. *Revisiting the Power of Prompt for Visual Tuning*.
   https://arxiv.org/abs/2402.02382
8. **[R8]** Zhang et al. *LLaMA-Adapter: Efficient Fine-tuning of Language
   Models with Zero-init Attention*. 2023.
   https://arxiv.org/abs/2303.16199

Local source companions:

- `docs/DA-VPT.pdf`;
- `docs/now/REPRODUCIBILITY_AND_DAVPT_BATCH.md`;
- `docs/ORDINAL_LOSS_AND_BATCH_BALANCE_RESEARCH.md`;
- `docs/now/3DINO_DECISION4_ANALYSIS.md`;
- `code/baselines/densetransformer/src/model.py`;
- `code/eviko_conv/ext/vpt.py`;
- `code/eviko_conv/model.py`.

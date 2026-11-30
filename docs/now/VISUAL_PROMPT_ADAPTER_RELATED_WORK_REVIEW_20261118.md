## 8. Hồ sơ thí nghiệm giải thích DA-VPT B2 (2026-11-20)

> Phần này là ghi chép thí nghiệm nội bộ được bổ sung vào tài liệu related-work theo yêu cầu. Đây không phải kết quả của bốn paper ở trên, cũng chưa phải bằng chứng giải thích lâm sàng hay nội dung đã được xác nhận trên test set.

### 8.1 Câu hỏi và phạm vi kết luận

Thí nghiệm khảo sát ba vấn đề riêng:

1. **Prompt có cấu trúc theo lớp trong feature space không?** So sánh prompt query với đặc trưng bệnh nhân và centroid từng lớp trong không gian metric mà B2 dùng.
2. **Prompt có đóng góp chức năng cho dự đoán không?** Che quyền truy cập MHSA của từng prompt hoặc tất cả prompt rồi đo thay đổi dự đoán.
3. **Bản đồ prompt-attention có ổn định và liên quan đến quyết định không?** So sánh bản đồ giữa năm seed, sau đó thay nội dung patch token được chú ý nhiều và đối chiếu với vùng ít attention/ngẫu nhiên.

Các câu hỏi này không đồng nghĩa với việc prompt có khái niệm con người đọc được, attention chỉ đúng tổn thương, hoặc prompt của lớp `c` chỉ tác động lên lớp `c`. Ánh xạ prompt 0–4 sang KL0–KL4 là quy ước huấn luyện của Proxy-Anchor, không phải ràng buộc nhân quả.

### 8.2 Mô hình và checkpoint được khảo sát

- Mô hình: native 3DINO ViT-L/24 với B2 DA-VPT, DenseBus weighted sum, năm raw deep prompt ở mỗi block và CLS-only classifier head.
- Mỗi block ghép năm prompt đã chuẩn hóa với `[CLS, 1000 patch tokens]` trước MHSA. Prompt query có thể đọc image keys; image query cũng có thể đọc prompt keys/values. Prompt output bị bỏ sau mỗi block; prompt không được sinh từ MRI hiện tại.
- B2 metric guidance: `ml_beta=ml_lambda=0.05`, `ml_last_n=1`; ánh xạ năm prompt theo KL0–KL4. Ở block cuối, Proxy-Anchor dùng prompt Q với CLS attention output và trung bình patch attention output.
- Checkpoint bundle: `checkpoints/13. 3DINO + DenseBus Weighted Sum + DA-VPT/seed42-46/`; dùng `best.pt` của từng seed. Metadata xác nhận cấu hình B2 và early stopping theo validation Accuracy. Checkpoint seed 42 ở epoch 27.
- Dữ liệu: R1 CSV SHA256 `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`; MRI root cục bộ `data/SAG_3D_DESS_v2_full/MRI_Numpy/`; pretrained 3DINO `pretrained/3dino_vit_weights.pth`.
- Môi trường phân tích cục bộ: RTX 4060 Laptop GPU, 8 GB VRAM. Đây là inference/diagnostics; không cập nhật trọng số.

### 8.3 Cohort và quy tắc dùng dữ liệu

Lấy cố định **20 bệnh nhân validation mỗi lớp KL**, tổng 100 bệnh nhân. `sampling-seed=42` được giữ giống nhau cho mô hình seed 42–46; cùng patient IDs, nhãn và thứ tự được dùng xuyên suốt các seed. Model seed và seed lấy mẫu validation là hai tham số khác nhau.

Lượt pilot ban đầu của seed 43–46 dùng cohort khác nên không đưa vào tổng hợp liên seed. Chỉ dùng các thư mục `*_fixedval_pilot_20261120` cho embedding/ablation đa seed; lượt sensitivity đã chạy lại cho cả seed 42–46 trên cohort cố định. Không dùng test split và không ghi các số này vào bảng kết quả mô hình chính.

Giới hạn quan trọng: cohort validation được dùng trong lựa chọn checkpoint khi train. Vì vậy đây là thăm dò trên validation đã tham gia model selection, không phải đánh giá độc lập về generalization.

### 8.4 Embedding và prompt ablation

**Embedding/retrieval.** Lưu prompt vectors theo layer, prompt Q ở layer cuối, patch-mean patient features theo đúng biểu diễn Proxy-Anchor, cosine similarity prompt–patient, nearest patients và prompt–class-centroid similarity. Đây là retrieval trong latent feature space, không phải pixel-space inversion; vector prompt không có một MRI duy nhất có thể khôi phục.

- Prompt gần centroid của lớp được gán nhất trong **25/25** so sánh prompt–seed.
- Lớp được gán nằm trong top-10 bệnh nhân gần nhất ở **205/250** vị trí (82%). Theo prompt 0–4: lần lượt `45/50`, `35/50`, `42/50`, `38/50`, `45/50`.
- Điều này cho thấy alignment có cấu trúc trong feature space, nhưng không chứng minh có ngữ nghĩa thị giác dễ diễn giải.

**Ablation.** Che cột key/value của prompt được chọn cho tất cả query trong MHSA ở cả 24 block, giữ nguyên sequence length. Vì prompt output bị bỏ và classifier chỉ đọc CLS, cách này tương đương về chức năng với bỏ prompt token khỏi tương tác của các token còn lại. Checkpoint không được fine-tune lại.

Accuracy trên cùng cohort 100 bệnh nhân:

| Can thiệp | Thay đổi Accuracy trung bình qua 5 seed | Khoảng theo seed | Tỷ lệ dự đoán đổi trung bình |
|---|---:|---:|---:|
| Bỏ prompt 0 | −0.4 điểm % | −2 đến +1 điểm % | 1.0% |
| Bỏ prompt 1 | +0.6 điểm % | 0 đến +1 điểm % | 0.8% |
| Bỏ prompt 2 | −0.2 điểm % | −1 đến +1 điểm % | 0.8% |
| Bỏ prompt 3 | +0.6 điểm % | −1 đến +2 điểm % | 1.8% |
| Bỏ prompt 4 | −0.8 điểm % | −3 đến +2 điểm % | 2.0% |
| Bỏ cả năm prompt | xấp xỉ 0 điểm % | −3 đến +4 điểm % | 3.6% |

Accuracy baseline của cohort pilot trung bình `64.0%` qua năm seed (SD giữa seed `4.1` điểm %, khoảng `59–69%`). Đây là số trên 100 ca validation cân bằng, không phải kết quả test chính thức.

Không prompt riêng lẻ nào thể hiện lợi ích Accuracy ổn định trên lớp được gán. Khi bỏ prompt, thay đổi accuracy của lớp được gán trung bình: prompt 0, 1 và 4 là 0 điểm %; prompt 2 là −1 điểm % (khoảng −5 đến 0); prompt 3 xấp xỉ 0 (khoảng −5 đến +5). Kết quả nhỏ và thay đổi theo seed; không thể suy ra prompt là thừa.

### 8.5 Phân tích attention và độ ổn định giữa seed

Thu QKV tại block `0, 6, 12, 18, 23`. Với từng prompt query, tính softmax attention theo từng head tới patch keys; lưu bản đồ patch attention điều kiện trên patch keys, tỷ lệ attention mass ban đầu đặt lên patch keys, effective patch count và top-10%-patch mass. Bản đồ được reshape về lưới token `10×10×10`; overlay thể hiện ba mặt phẳng MRI trực giao. Vì đã điều kiện hóa theo patch keys, cần xem cùng patch-mass gốc để tránh nhầm bản đồ phân bố tương đối với lượng attention lớn.

Độ ổn định tính pairwise trên 10 cặp seed, cùng 100 bệnh nhân, năm prompt và năm block. Các giá trị là trung bình mô tả trên patient/prompt/seed-pair; những quan sát này tương quan, không phải mẫu độc lập.

| Block | Spearman rank correlation | Overlap top 1% | Overlap top 5% | Overlap top 10% |
|---:|---:|---:|---:|---:|
| 0 | 0.500 | 0.343 | 0.410 | 0.419 |
| 6 | 0.211 | 0.137 | 0.223 | 0.280 |
| 12 | 0.229 | 0.120 | 0.203 | 0.255 |
| 18 | 0.515 | 0.136 | 0.257 | 0.352 |
| 23 | 0.601 | 0.262 | 0.473 | 0.546 |

Ở block 23, nếu chỉ xét prompt được gán cho nhãn thật của bệnh nhân, Spearman là `0.623`, overlap top 10% là `0.563`. Block cuối lặp lại tốt hơn các block giữa nhưng agreement vẫn một phần; không mô tả một map đơn lẻ như lời giải thích giải phẫu ổn định giữa seed. Top 1% tương ứng 10 trong 1,000 patch.

### 8.6 Can thiệp nội dung patch token theo attention

Can thiệp tại block 23. Với từng bệnh nhân, chọn prompt theo **nhãn thật** để lấy map; đây là phân tích chẩn đoán class-conditional, không phải quy trình suy luận dùng được khi triển khai. Thay nội dung embedding của `5/10/20` trong 1,000 patch có attention cao (0.5%/1%/2%) bằng một trong hai cách:

1. `mean`: mean patch embedding của chính bệnh nhân.
2. `donor_token`: embedding của patch ở vị trí khác trong cùng MRI.

Đối chứng dùng cùng số patch attention thấp và ba tập vị trí ngẫu nhiên xác định tất định. Random locations loại trừ hợp của top/bottom 20 vị trí; mức 5 và 10 dùng prefix của cùng tập random. Vị trí donor lấy riêng, không trùng target. Positional embedding vẫn gắn với vị trí target. Đây là can thiệp ở token space, không phải che/xóa voxel; donor-token cũng làm lệch tương ứng nội dung-vị trí giải phẫu.

Bảng dưới báo **true-class margin change của high-attention replacement trừ random-location replacement**. Số âm nghĩa là thay patch attention cao làm giảm margin mạnh hơn đối chứng random. Các số là trung bình qua năm seed:

| KL | Patch | Mean replacement | Donor-token replacement | Hướng qua seed (mean / donor) |
|---:|---:|---:|---:|---|
| 0 | 5 | +0.059 | +0.055 | dương 5/5 / 4/5 |
| 0 | 10 | +0.080 | +0.080 | dương 5/5 / 5/5 |
| 0 | 20 | +0.099 | +0.119 | dương 5/5 / 5/5 |
| 1 | 5 | −0.027 | −0.039 | âm 4/5 / 4/5 |
| 1 | 10 | −0.039 | −0.039 | âm 4/5 / 4/5 |
| 1 | 20 | −0.072 | −0.063 | âm 3/5 / 4/5 |
| 2 | 5 | −0.236 | −0.231 | âm 5/5 / 5/5 |
| 2 | 10 | −0.389 | −0.364 | âm 5/5 / 5/5 |
| 2 | 20 | −0.775 | −0.668 | âm 5/5 / 5/5 |
| 3 | 5 | −0.279 | −0.149 | âm 5/5 / 4/5 |
| 3 | 10 | −0.587 | −0.323 | âm 5/5 / 5/5 |
| 3 | 20 | −1.098 | −0.778 | âm 5/5 / 5/5 |
| 4 | 5 | −0.160 | −0.095 | âm 4/5 / 4/5 |
| 4 | 10 | −0.264 | −0.146 | âm 4/5 / 5/5 |
| 4 | 20 | −0.585 | −0.446 | âm 4/5 / 5/5 |

Với 20 patch, patient-bootstrap interval loại trừ 0 ở 4–5 seed cho KL2/KL3, tùy lớp và replacement mode; với KL4 cũng có tín hiệu âm nhưng không đồng đều cho mean replacement. KL1 nhiễu và KL0 có chiều margin ngược lại. Donor-token cho tác động nhỏ hơn mean ở KL3/KL4, nhưng pattern âm KL2/KL3 vẫn còn, nên không chỉ là artifact do thay bằng mean vector.

Accuracy high-attention trừ random ở 20 patch (điểm % trung bình qua seed; số seed có chênh lệch âm):

| KL | Mean replacement | Donor-token replacement |
|---:|---:|---:|
| 0 | +0.67 (âm ở 2/5 seed) | 0.00 (âm ở 1/5 seed) |
| 1 | −9.00 (âm ở 3/5 seed) | −11.33 (âm ở 5/5 seed) |
| 2 | −21.00 (âm ở 5/5 seed) | −23.00 (âm ở 5/5 seed) |
| 3 | −40.67 (âm ở 5/5 seed) | −33.67 (âm ở 5/5 seed) |
| 4 | −16.67 (âm ở 4/5 seed) | −12.00 (âm ở 5/5 seed) |

Accuracy cohort từng lớp chỉ có 20 ca mỗi seed nên bước rời rạc và biến động lớn; diễn giải cùng margin, patient bootstrap và số seed cùng hướng, không coi các điểm phần trăm này là ước lượng chính xác cho population. KL2/KL3 có hướng giảm Accuracy ở cả năm seed với hai replacement; KL4 cũng giảm gần như nhất quán; KL1 yếu hơn; KL0 hầu như không thay đổi.

### 8.7 Diễn giải tổng hợp

Các kết quả hỗ trợ phát biểu hẹp sau: prompt B2 có alignment theo lớp trong feature space; độ ổn định attention thay đổi theo depth và mạnh hơn ở block cuối; với KL2/KL3, nội dung patch token được prompt chú ý cao tại block cuối đóng góp vào true-class margin nhiều hơn các patch random tương ứng trong cohort pilot.

Kết quả ablation không cho thấy từng prompt là thành phần cần thiết riêng lẻ cho Accuracy. Một giải thích phù hợp với kiến trúc là thông tin có đường dư thừa qua CLS, patch token và các prompt khác; đây là giả thuyết về cơ chế, chưa được cô lập trực tiếp. KL0 có chiều perturbation khác; KL1 nhiễu; vì vậy không được tổng quát hóa thành một hiệu ứng đồng nhất cho mọi grade.

Không kết luận rằng prompt đã học khái niệm có thể đọc như văn bản, attention đã tìm lesion, hay MRI region được tô sáng là tổn thương. Phần pilot ban đầu chưa có test-set confirmation; phần mở rộng toàn bộ test được ghi ở mục 9. Test đã được dùng cho các chẩn đoán prompt này nên không còn là holdout chưa đụng tới cho các phân tích tiếp theo. Chọn prompt theo nhãn thật làm perturbation class-conditional; vị trí/embedding perturbation không tương đương thay đổi voxel MRI.

### 8.8 Protocol tái sử dụng và bước kế tiếp

Các script dùng để tái lập inference analysis:

- `code/ensemble/analyze_davpt_prompt_explainability.py` — embedding/retrieval, masking ablation và attention maps.
- `code/ensemble/perturb_davpt_prompt_attention_regions.py` — matched patch-content intervention.
- `code/ensemble/summarize_davpt_prompt_explainability.py` — tổng hợp embedding/ablation theo seed.
- `code/ensemble/summarize_davpt_attention_stability.py` — tương quan/overlap attention giữa seed.
- `code/ensemble/summarize_davpt_prompt_sensitivity.py` — tổng hợp perturbation.
- `code/ensemble/plot_davpt_prompt_explainability.py` — hình tổng hợp PNG/PDF.

Mục 9 đã mở rộng prompt–class diagnostics và attention stability ra toàn bộ test. Không gọi thêm phân tích trên cùng split là test confirmation độc lập. Bằng chứng độc lập tiếp theo cần external cohort hoặc test set mới chưa được xem; nếu có expert anatomical/pathology ROI mask, bổ sung ROI overlap hoặc lesion-specific intervention. Không đổi protocol huấn luyện để làm các phép kiểm tra inference này.

### 8.9 Artifacts và nguồn chi tiết

- Báo cáo kỹ thuật và lệnh chạy chi tiết: `docs/now/DAVPT_PROMPT_EXPLAINABILITY_PLAN_20261120.md`.
- Embedding/ablation đa seed: `output/prompt_explainability/davpt_b2_fixed100_multiseed_embedding_summary.csv`, `davpt_b2_fixed100_multiseed_ablation_summary.csv`, `davpt_b2_fixed100_multiseed_prompt_class_effects.csv`, `davpt_b2_fixed100_multiseed_selected_pair_by_seed.csv`.
- Tóm tắt mọi intervention attention và patch perturbation: `output/prompt_explainability/davpt_b2_fixed100_multiseed_attention_perturbation_summary.csv`.
- Attention stability: `output/prompt_explainability/davpt_b2_fixed100_attention_stability_20261120/attention_stability_summary.csv`, `attention_stability_by_seed_pair.csv`, `attention_stability_pairs.csv`.
- Perturbation sensitivity: `output/prompt_explainability/davpt_b2_fixed100_sensitivity_20261120/attention_sensitivity_multiseed_summary.csv` và `attention_sensitivity_multiseed_accuracy.csv`.
- Hình: `output/prompt_explainability/davpt_b2_fixed100_sensitivity_20261120/davpt_b2_prompt_explainability_sensitivity.png` và `.pdf`.
- Mỗi seed có 3,000 dòng perturbation ở `output/prompt_explainability/davpt_b2_seed{42,43,44,45,46}_sensitivity_20261120/`; attention analysis chung dùng 100 patient IDs cố định.
- Phân tích toàn bộ test, 5 seed: `output/prompt_explainability/davpt_b2_fulltest_seed{42,43,44,45,46}_20261121/`.
- Prompt–class summary và hình full test: `output/prompt_explainability/davpt_b2_fulltest_multiseed_summary_20261121/`.
- Attention stability toàn bộ test: `output/prompt_explainability/davpt_b2_fulltest_attention_stability_20261121/`.

Các CSV/NPZ per-patient và metadata trong những thư mục trên là nguồn để kiểm tra lại thống kê; các bảng tóm tắt trong phụ lục này là bản diễn giải gọn để không phải ghép kết quả từ nhiều file khi đọc hồ sơ nghiên cứu.

## 9. Mở rộng prompt–class diagnostics trên toàn bộ test (2026-11-21)

### Phạm vi

Chạy inference chẩn đoán trên đủ `1,636` ca test cho các checkpoint DA-VPT B2 đã chọn theo validation Accuracy, seed `42–46`. Cùng một test ID/label được dùng cho cả năm seed; số ca KL0–KL4 là `636/296/440/214/50`. CSV R1 có SHA256 `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`. Không fine-tune lại, không chọn checkpoint/ngưỡng trên test, và không cập nhật bảng kết quả chính. Tuy vậy, B2 và test split đã có exposure trong các lượt đánh giá/sàng lọc cấu hình trước đây. Đây là phân tích chẩn đoán mở rộng trên test đã dùng, không phải một lần xác nhận độc lập mới.

### Các phép đo bổ sung về prompt và grade

- **Cosine selectivity:** cosine giữa query Proxy-Anchor ở layer cuối và mean patch feature của từng ca; đo chênh cosine của prompt được gán so với bốn prompt còn lại, cùng one-vs-rest AUROC/AP.
- **Prompt-score confusion:** argmax trên năm cosine prompt để xem grade thật thường chọn prompt nào.
- **Liên hệ với classifier:** Spearman giữa cosine margin `assigned prompt − hardest other prompt` và margin logit `true class − highest competing class`, tính riêng trong từng KL.
- **Class-specific contribution:** mask từng prompt key/value ở mọi block; so sánh thay đổi true-class margin/Accuracy khi bỏ prompt được gán với trung bình khi bỏ bốn prompt khác.
- **Khác biệt phân bố attention:** tại block 23, so top-10%-patch conditional attention mass của prompt được gán với trung bình các prompt khác; đồng thời so độ ổn định bản đồ giữa seed.

### Kết quả alignment

| Prompt / assigned KL | Assigned-minus-other cosine | One-vs-rest AUROC | AP |
|---:|---:|---:|---:|
| 0 | 0.158 | 0.906 | 0.840 |
| 1 | 0.048 | 0.741 | 0.338 |
| 2 | 0.100 | 0.864 | 0.716 |
| 3 | 0.303 | 0.965 | 0.788 |
| 4 | 0.397 | 0.992 | 0.801 |

Argmax-prompt recall theo KL0–KL4 là `0.928/0.153/0.624/0.664/0.680`. KL1 là grade khó tách nhất: `64.1%` ca KL1 chọn prompt 0, `20.4%` chọn prompt 2, chỉ `15.3%` chọn prompt 1. KL3/KL4 có cạnh tranh chủ yếu giữa các prompt lớp kế cận. Vậy prompt chứa tín hiệu grade có cấu trúc, nhưng cấu trúc không đồng đều và identity map không phải phân loại prompt hoàn hảo.

Cosine margin của prompt được gán có tương quan Spearman mạnh với true-class logit margin trong từng grade:

| KL | N | Mean rho qua seed | Min–max qua seed |
|---:|---:|---:|---:|
| 0 | 636 | 0.949 | 0.938–0.966 |
| 1 | 296 | 0.853 | 0.781–0.929 |
| 2 | 440 | 0.915 | 0.904–0.927 |
| 3 | 214 | 0.940 | 0.931–0.959 |
| 4 | 50 | 0.911 | 0.882–0.954 |

Điều này cho thấy mức prompt–class alignment của bệnh nhân bám theo độ mạnh quyết định của classifier. Hai đại lượng cùng xuất phát từ một mô hình và backbone, vì vậy đây là liên hệ nội tại trong representation, không phải nguồn xác nhận độc lập hay quan hệ nhân quả.

### Bỏ prompt được gán có làm hại lớp đó không?

Accuracy thay đổi khi bỏ prompt được gán, đo trong đúng lớp đó, trung bình qua seed: KL0 `+0.25` điểm %, KL1 `−0.61`, KL2 `−0.09`, KL3 `+0.09`, KL4 `+0.80`. Bỏ prompt không tạo mức giảm Accuracy nhất quán cho lớp được gán.

So sánh matched-prompt removal với mean removal của bốn prompt khác, thay đổi true-class margin là `+0.0095/−0.0119/−0.0016/+0.0037/+0.0167` cho KL0–KL4; số seed cùng hướng dương lần lượt `3/5, 1/5, 2/5, 3/5, 4/5`. Across-seed point estimates đổi dấu ở từng lớp. Dù một vài bootstrap interval riêng từng seed loại trừ 0, hướng hiệu ứng không ổn định giữa seed, nên chưa có bằng chứng rằng prompt được gán là thành phần riêng biệt cần thiết cho lớp đó.

### Attention và kết luận

Ở block cuối, chênh top-10%-patch conditional attention mass của assigned prompt so với mean bốn prompt khác là KL0 `−0.038` (thấp hơn ở 4/5 seed), KL1 `+0.122` (cao hơn 5/5), KL2 `+0.153` (cao hơn 5/5), KL3 `−0.094` (thấp hơn 5/5), KL4 `−0.167` (thấp hơn 5/5). Các prompt có kiểu phân bố tập trung khác theo grade; đây chỉ là độ tập trung tương đối trong token grid, không cho biết vùng giải phẫu hoặc tổn thương nào.

Độ ổn định attention giữa 10 cặp seed ở block 23 là Spearman `0.598` và top-10% overlap fraction `0.549`; chỉ xét assigned prompts là `0.618` và `0.561`. Block 6/12 có Spearman `0.214/0.230`. Bản đồ ở block cuối ổn định hơn block giữa, nhưng vẫn chỉ trùng một phần.

Tóm lại, toàn bộ test củng cố hai phát hiện: prompt có alignment theo grade trong feature space và alignment này theo sát classifier margin; tuy nhiên, ablation không cho thấy hiệu ứng cần thiết theo lớp ổn định giữa seed. Attention có khác biệt phân bố theo lớp nhưng không thể diễn giải thành định vị bệnh lý. Không dùng các phân tích này để khẳng định prompt có ý nghĩa ngôn ngữ/hình ảnh mà con người đọc được hoặc đã xác định lesion.

### Artifacts full test

- Hình tổng hợp PNG/PDF: `output/prompt_explainability/davpt_b2_fulltest_multiseed_summary_20261121/davpt_b2_fulltest_prompt_class_relation.png` và `.pdf`.
- CSV alignment/ablation theo seed và tổng hợp: `output/prompt_explainability/davpt_b2_fulltest_multiseed_summary_20261121/`.
- Derived metrics per-seed and aggregate: `prompt_alignment_vs_classifier_margin_{by_seed,across_seeds}.csv` and `prompt_attention_class_contrast_block23_{by_seed,across_seeds}.csv` in that summary directory.
- Attention stability theo bệnh nhân, prompt, grade và block: `output/prompt_explainability/davpt_b2_fulltest_attention_stability_20261121/`.
- Kết quả per-seed và metadata provenance: `output/prompt_explainability/davpt_b2_fulltest_seed{42,43,44,45,46}_20261121/`.
- Quy trình kỹ thuật đầy đủ: mục 12 của `docs/now/DAVPT_PROMPT_EXPLAINABILITY_PLAN_20261120.md`.

## 10. Chạy lại full-test với eval batch 4 và che đồng thời cả năm prompt (2026-11-22)

### Protocol và kiểm tra tính đầy đủ

Chạy lại inference trên toàn bộ `1,636` ca test cho DA-VPT B2, seed `42–46`, dùng cùng checkpoint `best.pt`, CSV R1 và pretrained 3DINO như lượt trước. Eval batch là `4`, `num_workers=0`, BF16 AMP bật theo metadata của run. Không train lại, không chọn checkpoint từ test. Mỗi seed có đủ bảy điều kiện: baseline, bỏ từng prompt `0–4`, và `remove_all_prompts`. Điều kiện cuối mask cả năm vị trí prompt ở vai trò key/value trong MHSA của mọi block; CLS-only head và checkpoint giữ nguyên.

Runner hoàn tất cả năm seed, tổng hợp prompt–class, độ ổn định attention và xuất đủ sáu bộ confusion matrix. Metadata của từng seed ghi `evaluation_batch_size=4`, `sample_count=1636`, cùng SHA256 của checkpoint, CSV và pretrained. Kết quả vẫn là phân tích khám phá trên test split đã được xem trong các đợt trước, không phải xác nhận độc lập.

### Accuracy và đối chiếu với con số baseline trước đó

Accuracy là trung bình qua năm seed; SD là sample SD giữa seed. `Δ Accuracy` là chênh lệch paired với baseline cùng seed.

| Điều kiện | Accuracy mean ± SD (%) | Δ Accuracy mean ± SD (điểm %) |
|---|---:|---:|
| Baseline | 67.152 ± 0.566 | 0.000 ± 0.000 |
| Mask prompt 0 / KL0 | 67.200 ± 0.455 | +0.049 ± 0.268 |
| Mask prompt 1 / KL1 | 67.249 ± 0.355 | +0.098 ± 0.269 |
| Mask prompt 2 / KL2 | 67.188 ± 0.598 | +0.037 ± 0.141 |
| Mask prompt 3 / KL3 | 67.311 ± 0.468 | +0.159 ± 0.336 |
| Mask prompt 4 / KL4 | 67.176 ± 0.668 | +0.024 ± 0.165 |
| Mask cả năm prompt | 67.225 ± 0.678 | +0.073 ± 0.152 |

Baseline mới `67.1516%` gần như trùng với trung bình `67.1638%` tính trực tiếp từ năm `test_metrics.json` đã lưu: chênh `−0.0122` điểm %. SD tương ứng là `0.5662` và `0.5423` điểm %. Bản full-test batch 1 cũ có baseline mean `67.1883%`; vì vậy batch 4 đưa con số về sát baseline official `67.16%`.

Mệnh đề “che KL0 làm Accuracy giảm `0.69` điểm %” không được tái hiện trong các artifact full-test đang lưu. Bảng batch 1 cũ cho mask KL0 là `+0.0367` điểm % so với baseline; lượt batch 4 này là `+0.0489` điểm %. Nếu `−0.69` lấy từ một lần chạy khác thì cần xác định artifact và quy tắc tính cụ thể trước khi dùng con số đó.

Biến động theo seed cho thấy hiệu ứng nhỏ và không đồng nhất. Với mask cả năm prompt, Δ Accuracy theo seed `42–46` lần lượt là `+0.122, −0.183, +0.183, +0.061, +0.183` điểm %. Patient-bootstrap 95% CI trong từng seed đều chứa 0 cho điều kiện mask cả năm; không seed nào có CI loại 0 cho prompt 1, 2 hoặc 4. Prompt 0 và 3 mỗi prompt chỉ có một seed trong năm có CI loại 0; đây là các so sánh khám phá và chưa hiệu chỉnh cho nhiều phép thử.

So với lượt batch 1, baseline chỉ đổi nhãn dự đoán ở `1, 0, 6, 6, 1` bệnh nhân tương ứng theo seed `42–46`. Chênh Accuracy lớn nhất là `0.2445` điểm % (seed 44, năm ca đúng chuyển thành sai và một ca sai chuyển thành đúng). Chênh lệch nhỏ giữa hai lượt phù hợp với một số ít trường hợp sát ranh giới quyết định; các kết luận về masking cần dựa trên hiệu ứng paired và độ biến thiên theo seed, không chỉ một con số Accuracy tổng.

### Điều gì đổi khi mask prompt

Mask từng prompt làm đổi dự đoán trung bình `0.72–1.60%` ca. Mask cả năm làm đổi `4.108%` dự đoán, nhưng mean Accuracy chỉ tăng `0.073` điểm %, QWK từ `0.8174` lên `0.8202`, và macro-F1 từ `61.56%` lên `62.34%`. Vì vậy prompt đang tác động tới một phần quyết định/điểm số, nhưng phép ablation hiện tại không cho thấy các prompt là thành phần cần thiết để duy trì global Accuracy. Mức thay đổi tổng thể còn nhỏ và thay đổi theo seed.

Confusion matrix row-normalized trung bình của mask cả năm cho thấy thay đổi phân bố theo lớp:

| True KL | Test support | Baseline recall | Mask cả năm recall | Chênh (điểm %) |
|---:|---:|---:|---:|---:|
| 0 | 636 | 90.3% | 90.0% | −0.3 |
| 1 | 296 | 15.4% | 17.4% | +2.0 |
| 2 | 440 | 66.4% | 65.8% | −0.6 |
| 3 | 214 | 71.9% | 71.5% | −0.4 |
| 4 | 50 | 64.8% | 66.8% | +2.0 |

KL1 tăng đúng lớp được dự đoán nhưng vẫn có 25.2% ca KL1 bị nhầm thành KL2 và 57.0% bị nhầm thành KL0 sau khi mask cả năm. KL4 chỉ có 50 ca test, nên mức tăng recall 2 điểm % tương ứng khoảng một ca trên mỗi seed trung bình và có SD lớn. Không nên diễn giải hai mức tăng này thành cải thiện ổn định.

Prompt–class cosine AUROC gần như trùng với phân tích batch 1: prompt 0–4 lần lượt `0.906, 0.741, 0.865, 0.965, 0.992`. KL3/KL4 có cosine selectivity cao, KL1 thấp hơn rõ. Khi đặt cạnh masking, kết quả cho thấy alignment trong embedding space không đồng nghĩa với việc bỏ prompt đó sẽ làm giảm Accuracy của lớp tương ứng.

### Attention và giới hạn diễn giải

Độ ổn định attention giữa seed khi tính trên cùng toàn bộ test cohort:

| 3DINO block | Spearman rank correlation | Top-10% patch overlap |
|---:|---:|---:|
| 0 | 0.503 | 0.420 |
| 6 | 0.214 | 0.281 |
| 12 | 0.230 | 0.257 |
| 18 | 0.514 | 0.348 |
| 23 | 0.598 | 0.549 |

Pattern này gần như lặp lại lượt batch 1: block 6/12 kém ổn định hơn, block 23 ổn định nhất nhưng agreement chỉ ở mức vừa phải. Overlay 3 mặt phẳng cho thấy các prompt tạo map khác nhau trên một ca đại diện; riêng ảnh minh họa không chứng minh vùng giải phẫu hay tổn thương được chú ý. Cần ROI chuyên gia hoặc một cohort ngoài nếu muốn phát biểu về localization.

### Artifacts của lượt batch 4

- Per-seed predictions, embeddings, attention maps, overlays, metadata: `output/prompt_explainability/davpt_b2_fulltest_seed{42,43,44,45,46}_bs4_retry2_20261122/`.
- Summary prompt–class và hình: `output/prompt_explainability/davpt_b2_fulltest_bs4_retry2_20261122_summary/`.
- Attention stability CSV và hình: `output/prompt_explainability/davpt_b2_fulltest_bs4_retry2_20261122_summary/attention_stability/`.
- Sáu confusion matrix PNG/PDF/CSV, gồm mask từng KL0–KL4 và mask cả năm prompt: `latex_dacn/graphics/results/davpt_b2_prompt_*_masking_confusion_seed42_46_evalbatch4_bs4_retry2_20261122.*`.
- Hình mask cả năm: `latex_dacn/graphics/results/davpt_b2_prompt_all5_masking_confusion_seed42_46_evalbatch4_bs4_retry2_20261122.png`.
- Overlay ví dụ seed 42, true KL2, block 23: `output/prompt_explainability/davpt_b2_fulltest_seed42_bs4_retry2_20261122/prompt_attention_overlays/kl2_block23_prompt_attention.png`.
- Trạng thái/log hoàn tất: `output/prompt_explainability/logs/davpt_b2_fulltest_bs4_retry2_20261122/`.
- Batch-aware inference và runner: `code/ensemble/analyze_davpt_prompt_explainability.py`, `code/ensemble/run_davpt_prompt_explainability_bs4.ps1`.

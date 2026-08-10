[PHẦN CHUYÊN VỀ EViKO ]

> **⚠️ ĐÍNH CHÍNH SỐ LIỆU (cập nhật 2026-07-07):** Các con số accuracy trong paper/notebook cũ
> (vd "65.95") **có sai sót, không dùng nữa**. **SOTA nội bộ thật = accuracy 65.71%** — đây là mốc
> tham chiếu DUY NHẤT để so mọi run về sau. Mọi chỗ ghi 65.95/63.63… bên dưới giữ lại cho ngữ cảnh
> lịch sử nhưng **đã bị thay thế bởi 65.71%**. Run v4 3DINO ViT-L (log.txt) = acc 65.10 / QWK 0.8112
> ⇒ vẫn **dưới** mốc 65.71%.

1. PHIÊN THỨ NHẤT
# Tóm tắt phiên làm việc — Dự án KOA / EViKO-Conv

## Bối cảnh dự án
Nghiên cứu phân loại độ Kellgren-Lawrence (KL 0–4) của thoái hóa khớp gối (KOA) từ ảnh MRI 3D, dùng PEFT trên ViT đóng băng. Lịch sử ba phiên bản:
- **GAViKO** (paper cũ, prompt-based: CGPR/GPA, LLSA/MWSA, PCF, PRE) → **bị reject**.
- **EViKO** (nâng cấp, đổi tên module, thêm CNN baseline + interpretability) — vẫn còn prompt-based.
- **EViKO-Conv** (hướng mới đang làm): **pivot bỏ prompt**, chuyển sang **conv-bypass adapter 3D** (Convpass mở rộng) + channel/spatial attention (CBAM) + **dense cross-layer** + (tùy chọn) VPT/CLS-gating.

## Lý do reject (từ checklist reviewer)
Novelty kiểu "ghép module có sẵn"; gain marginal so với độ phức tạp; chỉ một dataset (OAI), không cross-dataset (MOST "bị chặn"); thiếu CNN baseline; interpretability chưa được chứng minh. **Quan trọng:** vấn đề KHÔNG phải accuracy thô (EViKO ~65.95/Kappa 81.46 — **số cũ sai, xem đính chính đầu file: SOTA thật 65.71%** — đã ≈ tie DenseNet-121), mà là **story + novelty + marginal-gain + no cross-dataset**.

## Thông số kỹ thuật đã chốt
- Input MRI 160×160×120 → patch 16×16×12 → lưới token **(10,10,10) = 1000 patch + 1 CLS**, dim 768, depth 12.
- Backbone ViT-B/16 in21k inflate 3D, **đóng băng**; chỉ train adapter + head.
- Loss hiện tại: **Focal/CE**; QWK chỉ là metric (chưa có ordinal loss).
- Lưới token đã **isotropic 10³** (anisotropy xử lý ở patch-embedding).

## Tình trạng code hiện tại (audit Claude Code)
Repo có 3 dòng: `code/GAViKO/` (paper cũ, chỉ tham chiếu pipeline), `code/*.ipynb` (baseline PEFT + dòng dense mới `EviKo_V3`), `cvpt-koa/` (không liên quan).

Dense hiện tại (`UnifiedDenseAdapter`) là **windowed concat-and-project** (window=12=depth nên tình cờ phủ hết). **Lệch spec ở:** dùng concat thay weighted-sum, không dim-constant, không có trọng số W diễn giải, channel+spatial bị nhồi chung 1 adapter.

## Các quyết định kiến trúc đã chốt

**DenseBus (đã duyệt bản phác, cho code):**
- **2 bus trục pre/post** (KHÔNG thêm bus 3/4). Trục pre/post = trục channel/spatial (đúng `new_architecture.png`): `pre = conv + channel-attn`, `post = conv + spatial-attn`. Sửa lỗi cũ là nhồi cả CBAM vào 1 adapter.
- **weighted-sum** thay concat: tham số `W (L,L)` tam giác dưới + softmax theo hàng; inject **trong bottleneck, sau down-proj trước conv** (`g = g + dense_in`); dim-constant. **Giữ concat làm nhánh ablation.**
- `dense_mode ∈ {none, adjacent, full}` tường minh; `W` lộ ra để vẽ **heatmap diễn giải**; `dense_sparsify` prune link nhỏ → finding "sparse-dense".
- **3 câu trả lời chốt:** (a) bus **chỉ mang 1000 patch, loại CLS**; (b) bottleneck đẩy lên bus là **`a` (sau conv+attn)**; (c) **gộp down 768→dp một tầng** (bỏ tầng 32 trung gian), `dp` thành hyperparam sweep (mặc định 16, nâng 24–32 nếu underfit).
- **2 fix:** adjacent chỉ giữ `history[-1:]`; reparameterize phải có **unit test** `allclose`.

**Conv:** rút multi-scale về **3³ dilated {1,2,3}** (vì lưới chỉ 10³, 7³ ≈ global trùng attention) + **reparameterize** (gập 3 nhánh tuyến tính → 1 conv 7³ lúc inference = gain miễn phí, lá chắn chống "complexity"). Sigmoid attention không gập được.

## Phân loại cải tiến (thứ tự ưu tiên)

**Vào ngay (cùng DenseBus):** conv dilated + reparameterize; `dp` sweep.

**Để A–D (sau khi DenseBus pass, code riêng):**
- **CORN ordinal loss** (ưu tiên #1, khớp metric QWK). **Giữ Focal default, CORN + focal_corn là flag** — đừng đổi default âm thầm, để ablation quyết. Cách gộp đúng = **focal-CORN** (focal-BCE bên trong từng nhị phân của CORN), một head K-1, không nhồi 2 head.
- **CLS-gating** (`up = gate(cls) ⊙ up` trước residual).
- **VPT** (`use_vpt=False` mặc định, chỉ bật khi ablate).

**Song song, không chặn:** bọc backbone sau interface `BackboneAdapter` ngay, nhưng **chưa swap weight** (chờ verify license).

**Chưa làm tới khi lõi có số:** Coordinate-Attention, LoRA-on-QKV, deformable conv.

## Backbone — vấn đề "ImageNet không hợp MRI"
Bottleneck nghi ngờ đúng, nhưng **không cần tự pretrain** — có ViT-3D-y-khoa public để swap. Ràng buộc cứng: design dense-bus cần **vanilla ViT** (lưới token không đổi); hierarchical (Swin/MiM-hybrid) phá bus.

Ứng viên (xếp hạng):
1. **3DINO-ViT** — vanilla ViT, ~100k volume (70k MRI), mạnh low-data, public. **Vướng license CC BY-NC-ND** (rủi ro vì có GSOFT trong author list).
2. **BrainFound / SL-MAE** — vanilla ViT-B, MRI não, license dễ hơn.
3. **MR-Transformer** — knee MRI + OAI/MOST, NHƯNG là ImageNet + full-finetune (KHÔNG phải backbone để swap, KHÔNG giải domain gap); task khác (TKR binary, không phải grading) → **chỉ là must-cite/baseline**.
4. **SuPreM** (đã dùng, CT, Swin), **VoCo** (CT, Swin), **Triad** (MRI nhưng Swin → phải sửa adapter).

**Chiến lược:** chạy adapter trên ≥3 backbone (3DINO + MRI-ViT-não + ImageNet-inflate mốc) → trình bày **backbone-agnostic**, biến "chờ backbone" thành kết quả khoa học. Team pretrain riêng dùng MiM (CT, hybrid) → **nên tách nhóm, đừng chờ**.

## Việc còn treo (cho phiên sau)
- Viết pseudocode `losses.py` (head K-1, đếm-ngưỡng, focal_corn) nếu cần.
- Verify license cụ thể + cách load (input shape, patch, CLS) của 3DINO/SuPreM để viết nhánh `BackboneAdapter`.
- Ghi chú spec: bỏ anisotropic, CBAM-ablate (đặc biệt spatial-attn có thể trùng conv → ablate bật/tắt), LoRA-để-sau.
- Các hướng cross-domain rẻ (OAI sequence split DESS↔TSE, instance-norm) cho điểm reject về generalization.
- File spec đã tạo: `EViKO-Conv_architecture_spec.md` (bản tiếng Anh cho Claude Code).

## Trạng thái hiện tại
Bản phác DenseBus đã được duyệt + có prompt chốt để dán cho Claude Code. Bước kế tiếp: Claude Code code DenseBus → xác nhận weighted-sum ≈ concat (acc) nhưng nhẹ hơn + có heatmap W → CORN → CLS-gating → chạy A–D đầy đủ + bảng ablation `dense_mode × dense_mix × attn × loss`.

---

Bạn lưu tóm tắt này và mở phiên mới với nó là tôi nắm lại được toàn bộ ngữ cảnh. Phiên sau bạn muốn bắt đầu từ đâu — kết quả chạy DenseBus, viết `losses.py`, hay xử lý phần backbone/license?


2. PHIÊN THỨ HAI
# Tóm tắt phiên — DenseBus pass → Step 2 (backbone/model) + tích hợp 3DINO + khung biện luận reject

*Nối tiếp bản tóm tắt trước; mọi spec kỹ thuật cũ (160×160×120, lưới 10³, ViT-B/16 in21k đóng băng, DenseBus 2 bus pre/post = channel/spatial, weighted-sum, conv 3³ dilated + reparameterize, backbone-agnostic) vẫn giữ nguyên. Phần dưới là những gì phiên này chốt thêm.*

## Trạng thái code (đầu phiên)
Claude Code báo: **DenseBus core xong + pass test; A–D xong.** Đề xuất **Step 2**: viết `eviko_conv/backbone.py` (`BackboneAdapter` cho `vit_inflated`, port `interpolate_pos_embedding_3d` + `smart_kernel_inflation` từ notebook) và `eviko_conv/model.py` (ráp 12 block ViT đóng băng + 2 `DenseBranch` pre/post + head CLS, assert lưới (10,10,10), identity tại init).

## Quyết định Step 2
Duyệt **nguyên tắc**, nhưng bắt Claude Code đưa **phác interface + token layout trước** (review-first như DenseBus). Lý do: `BackboneAdapter` là *seam để swap backbone* (gánh story backbone-agnostic); token layout (loại CLS khỏi bus, giữ grid (10,10,10)) là chỗ bug ngầm đắt. Phần port inflate/pos-embed thì code thẳng, không cần review.
4 thứ cần trong phác: (a) chữ ký `BackboneAdapter` + 2 hook pre/post mỗi block; (b) token layout — chỗ tách/ghép CLS, assert grid; (c) config nhận vào (native patch/grid/pos-embed shape) để **cùng interface về sau nhận backbone khác**; (d) identity-at-init (zero-init up-proj). Giữ CORN/CLS-gating/VPT **ngoài** step. Mục tiêu: có spine để train thật → số **weighted_sum vs concat trên backbone cố định**.

## Tích hợp 3DINO — quyết định + cảnh báo
User đổi ý so với plan gốc: **muốn wire cả 3DINO + ImageNet để chạy cả hai luôn.** OK, nhưng giữ kỷ luật một biến.
- **Nguồn:** `AICONSlab/3DINO-ViT` trên HF; file `3dino_vit_weights.pth` **1.42 GB, pickle**; license **cc-by-nc-nd-4.0**; arxiv 2501.11755; DINOv2 chuyển sang 3D, **vanilla ViT** (không phá bus — tốt).
- **Cảnh báo kỹ thuật (bắt inspect trước khi viết loader):** size chưa chắc — 1.42GB có thể là **ViT-L weights-only** HOẶC **ViT-B full DINO checkpoint** (teacher+student+head+optimizer); DINOv2 có **LayerScale**, có thể có **register tokens**, patch native **14 ≠ 16×16×12** của mình; pickle → load từ repo gốc, có thể phải bóc `teacher.backbone.*` + strip prefix.
- **Prompt đã viết cho Claude Code:** mở `BackboneAdapter` thành **registry** {`vit_inflated`, `vit_3dino`}, 6 step theo thứ tự: **inspect checkpoint → báo cáo config → loader/remap → grid invariant (nội suy pos-embed + inflate patch-embed về (16,16,12)) → token layout (strip register, assert grid, bus chỉ 1000 patch) → parameterize theo `embed_dim`/`n_blocks` (không hardcode 768/12) → sanity (identity-at-init cả 2 backbone, forward-shape test, xác nhận frozen)**. `backbone` = config key riêng; CORN/CLS-gating/VPT vẫn ngoài.
- **Logistics:** tải về **đúng máy chạy Claude Code**, đặt `weights/3dino_vit_weights.pth`, đưa **PATH không phải URL**; Claude Code không accept license/auth hộ được.
- **License:** chạy thử local cho nghiên cứu OK; cẩn thận khi viết **claim trong paper** (có patent Sunnybrook đang hiệu lực = đúng mối lo GSOFT). Hedge = chiến lược backbone-agnostic ≥3 backbone.
- **Kỷ luật một biến:** cố định backbone khi so dense-mix; cố định dense-mix khi so backbone. Hai backbone ≠ trộn chung một bảng ablation.

## Khung biện luận cho paper (novelty + phản bác reject)

**Hai lần "đập" — đừng gộp:**
- *GAViKO→EViKO:* giữ prompt, rename+refine. 0.89M→1.24M (~+40%), acc 63.63→65.95, kappa 79.39→81.46 = **tie DenseNet-121** (65.75/81.42) ở ~9× ít params. Đáng về **số**, nhưng không fix reject. *(⚠️ số acc cũ sai — **SOTA nội bộ đúng = 65.71%**, xem đính chính đầu file.)*
- *EViKO→EViKO-Conv:* mới là teardown local(LLSA)+VP(CGPR/GPA/PCF/PRE)→conv-bypass. Nhắm vào **reject**, không phải số.

**Vì sao đổi backbone KHÔNG cứu (từ nhận định reviewer):** reviewer/editor **không nhắc backbone lần nào**. 5 trục reject:
1. Novelty incremental — R2 #8: *"well-engineered combination of existing modules rather than a fundamental contribution"* (R1 #1–2, Editor).
2. Marginal-gain vs complexity (R2 #8–9).
3. Single dataset OAI, no cross-dataset (R1 #3, R2 #10).
4. Thiếu CNN baseline (R1 #4) — **dữ liệu của chính nhóm: 3D CNN đa số THẮNG method**, đưa vào Discussion như trade-off → tín hiệu thật = *cần inductive bias CNN*, không phải ViT xịn hơn.
5. Interpretability chưa chứng minh (R2 #11).

→ **0/5 trục sửa được bằng swap backbone; #2 còn tệ đi** (backbone mạnh nâng sàn baseline → co delta của adapter). Hai chẩn đoán trực giao: "ImageNet không hợp MRI → accuracy" (nội bộ) vs "contribution + validation" (reviewer — cái gate acceptance). Chỉ chữa cái nội bộ = bị reject lại nguyên văn.

**Phân lớp đóng góp [Nhóm trước] / [Claude]:**
- **L0 adapt 2D→3D:** nhóm xây (reuse pretrain, from-scratch kém hẳn 54/62 vs 62/77) / Claude tổng quát hóa sau `BackboneAdapter`.
- **L1 backbone:** nhóm frozen ViT-B PEFT / Claude thêm trục swap — **validation device, KHÔNG phải fix lõi**.
- **L2 local:** nhóm MWSA/LLSA (biên-trên-param, trùng global trên 10³) / Claude thay **conv dilated {1,2,3} + reparameterize→7³**.
- **L3 prompt:** nhóm GPA/CGPR (**cột thu lôi** "combination of existing modules"; trần frozen-attention) / Claude thay **conv-bypass adapter + channel(pre)/spatial(post) attn**, VP→flag.
- **L4 cross-layer:** nhóm **KHÔNG có** / Claude **DenseBus** (weighted-sum, W tam-giác+softmax, dense_mode, sparsify, heatmap) = **novelty thật**.
- **L5 loss:** nhóm Focal/CE (QWK chỉ metric) / Claude **Focal-CORN** head K-1.
- **L6 validation:** nhóm (EViKO) thêm CNN baseline + viz / Claude thêm backbone-agnostic + cross-sequence (DESS↔TSE, instance-norm vì MOST chặn) + W-heatmap + ma trận ablation.
- **Ánh xạ:** trục tử huyệt **#1–2 sửa ở L2–3–4** (không ở backbone); #3 ở L0+1+6; #5 ở L4+6.

**Cảnh báo trung thực:** conv/dense/CORN/CBAM **cũng là primitive mượn** → nguy cơ lặp grab-bag ở tầng cao hơn. Cứu: **một câu thesis duy nhất** ("tiêm 3D-CNN inductive bias còn thiếu vào ViT đóng băng + hợp nhất chéo tầng có diễn giải") + **đẩy DenseBus (L4) làm đóng góp cấu trúc chính**, phần còn lại là design choice phục vụ thesis, không đồng-novelty.

## 5 bước tới kiến trúc đích
1. **Lõi + số dense (đang làm):** DenseBus weighted-sum vs concat + conv dilated + reparameterize + sweep `dp`, trên `BackboneAdapter` (`vit_inflated` + `vit_3dino` wired). Chốt: weighted-sum≈concat acc nhưng nhẹ hơn + heatmap W + unit test reparameterize `allclose`.
2. **Ordinal loss:** Focal-CORN (focal-BCE trong từng nhị phân CORN), head K-1, Focal default + CORN flag.
3. **Ablate prompt-era (VPT + CLS-gating):** bằng chứng thực nghiệm *bảo vệ teardown*.
4. **Backbone-agnostic (≥3 backbone) + cross-domain rẻ** (DESS↔TSE, instance-norm).
5. **Ma trận ablation đầy đủ** (dense_mode × dense_mix × attn × loss × backbone) + interpretability (W-heatmap, channel/spatial maps) + CNN baseline.
- **KHÔNG trong 5 bước:** Coordinate-Attention, LoRA-on-QKV, deformable conv (chỉ khi lộ lỗ hổng cụ thể).

## Việc treo / next
- Duyệt phác `BackboneAdapter`/`model.py` của Claude Code (interface + token layout) rồi cho code → train lấy số weighted_sum vs concat trên `vit_inflated`.
- Tải `3dino_vit_weights.pth` về máy chạy Claude Code → chạy prompt registry (inspect trước, báo cáo config trước khi viết loader).
- Verify license 3DINO cụ thể trước khi build claim paper.
- Treo cũ giữ nguyên: pseudocode `losses.py` nếu cần; ghi chú spec CBAM-ablate / bỏ anisotropic / LoRA-để-sau; `EViKO-Conv_architecture_spec.md`.

## Trạng thái hiện tại
Đang chờ user: (a) duyệt Step 2 theo hướng **review-first** (đưa phác trước) hay code thẳng; (b) tải 3DINO checkpoint về để chạy prompt registry. Phiên sau muốn bắt đầu từ đâu — số DenseBus (weighted_sum vs concat) trên `vit_inflated`, kết quả inspect 3DINO, hay viết `losses.py`?



[PHẦN CHUYÊN PRETRAIN MODEL]
1.PHIÊN THỨ NHẤT
# Tóm tắt phiên — Dự án KOA / Pretrain backbone 3D knee MRI

## Bối cảnh & vấn đề
Phân loại độ Kellgren–Lawrence (KL 0–4) thoái hóa khớp gối từ MRI 3D. Hướng chính **EViKO-Conv**: vanilla ViT-B đóng băng + **DenseBus PEFT adapter** (conv dilated 3³ {1,2,3} + reparameterize; 2 bus channel/spatial; weighted-sum ma trận W tam giác-dưới + heatmap diễn giải) + head ordinal **focal-CORN**. Paper cũ bị reject vì novelty kiểu "ghép module", gain marginal, một dataset, thiếu cross-dataset. **Blocker thật = backbone ImageNet-inflate không hợp domain MRI** → lập team pretrain song song, lấy cảm hứng từ I-JEPA, MiM, VasoMIM.

## Sáu paper đã đọc — cốt lõi & vai trò
- **I-JEPA**: dự đoán trong *latent* (không pixel) → hợp frozen-probe, kháng nhiễu MRI, vanilla ViT, không cần augmentation. Chống collapse bằng EMA + stop-grad + predictor bất đối xứng. → **khung xương**.
- **MiM**: đa thang đo qua *mask-in-mask* + cross-level alignment (InfoNCE, α nhỏ để tránh collapse). Nhưng **gắn với backbone phân cấp** → xung khắc DenseBus. → mượn *ý tưởng objective*, không mượn backbone.
- **VasoMIM**: *anatomy-guided masking* (che vào vùng quan trọng, weak-to-strong) + consistency loss; template "filter Frangi → segmentor nhẹ đóng băng" để xử lý class-imbalance. → **cách che** (port được lên JEPA).
- **LVM-Med** (paper được giao discuss): SSL y tế 1.3M ảnh, contrastive reframe thành **graph matching bậc hai** (vertex affinity global+local, edge affinity bậc hai, black-box gradient xuyên solver tổ hợp). Chứng minh **in-domain pretrain ≫ mô hình tổng quát khổng lồ**. Nhưng **2D + contrastive**. → must-cite + baseline, không phải khung.
- **Vol-JEPA / NeuroVFM**: JEPA + anatomy/foreground masking + **vanilla 3D ViT** + EMA + smooth-L1 latent, trên 5.24M volume não; rẻ hơn 3D-DINO >7×. → **gần như chính là đề xuất, đã chứng minh trên 3D y tế**; cho template masking (foreground mask, gieo tâm tới ~85%, hai cấu hình ngoại biên↔sâu).
- **LeJEPA**: lý thuyết "embedding tối ưu = Gaussian đẳng hướng" + objective **SIGReg** (chiếu ngẫu nhiên + khớp characteristic-function, tuyến tính) thay EMA/stop-grad/teacher → không heuristic, 1 hyperparam, ổn định; **train-loss tương quan ~94.5% với linear-probe** (chọn checkpoint không cần nhãn). → nâng cấp *động cơ chống-collapse* + sửa đúng lỗi hiện tại của team.

## Các làm rõ khái niệm trong phiên
- **Ba họ SSL**: invariance-based (kéo embedding hai view augment lại gần — bias augmentation vô nghĩa/hại với MRI); generative/MAE (vẽ lại pixel — học cả nhiễu, miễn nhiễm collapse); JEPA (dự đoán latent — semantic + kháng nhiễu, có rủi ro collapse).
- **EMA**: θ̄ ← τθ̄ + (1−τ)θ, bản sao chậm đã làm mượt của online net; cho *mục tiêu ổn định* + *stop-gradient ngầm* → chống collapse.
- **Collapse**: encoder xuất hằng số/không gian con thấp chiều. I-JEPA chống bằng EMA+stop-grad; MiM bằng reconstruction (neo thật) + negatives; VasoMIM gần như không có (target ngoại sinh cố định); LeJEPA bằng SIGReg (ép Gaussian đẳng hướng, không cần EMA).
- **Backbone phân cấp xung khắc DenseBus**: weighted-sum cross-layer cần *cùng lưới token + cùng dim*; phân cấp đổi cả hai giữa các stage → cộng vô nghĩa, reparameterize/heatmap-W vỡ, multi-scale trùng việc adapter (kích lại lý do reject). *Không tuyệt đối bất khả*: tách "objective phân cấp" (giữ trên vanilla ViT) khỏi "backbone phân cấp"; nếu buộc dùng thì chọn loại conv-stem + transformer-trunk-cố-định, chỉ đấu bus vào trunk.
- **Hai "multi-scale" không trùng**: pretrain-multi-scale định hình *nội dung feature đóng băng*; adapter-multi-scale *đọc lại và trộn feature cho task KL* — khác công đoạn, khác đối tượng (chồng lấn nhẹ, giải quyết bằng ablation).
- **Mamba**: khả thi kỹ thuật nhưng **không nên pivot dòng chính** — không chạm blocker thật, hệ sinh thái backbone pretrain 3D y tế mỏng, phá story dense-bus, và bản thân còn tranh cãi (MambaOut). Chỉ nên để làm một backbone trong ablation backbone-agnostic.

## Tình hình team (giải mã từ tin nhắn)
Phúc chạy MiM → **quá chậm** (~84 ngày/300 epoch trên RTX 5060 Ti 16GB). Anh Hùng **bỏ MiM, pivot sang JEPA vanilla cho MRI** (đúng khuyến nghị), nhưng kết quả "ù ù cộc cộc": **loss giảm đều mà downstream fail**, nghi **mask quá đơn giản → model dễ đoán target**. Từng dính bug **chọn sai checkpoint**. Team mở rộng + đang xem LVM-Med; bạn được giao discuss paper đó. → Chẩn đoán "mask quá dễ" chính là lỗ hổng mà anatomy-guided + multi-scale masking vá; Vol-JEPA/Seg-JEPA là bằng chứng trực tiếp.

## Phương pháp luận cuối — hai track + hợp đồng giao diện
**Track 1 (paper chính, nơi đặt novelty):** vanilla 3D ViT đóng băng → DenseBus adapter → focal-CORN ordinal head. Mỗi paper map vào một dòng ablation.

**Track 2 (pretrain, kẻ bật đèn xanh):** sản xuất vanilla 3D ViT hợp domain gối. Recipe = **masking kiểu Vol-JEPA** (knee-foreground, gieo tâm tới ~85%, hai cấu hình) + **objective SIGReg của LeJEPA** thay EMA (ablate cả hai) + **delta**: target đa-cỡ (ý MiM, trong latent), tùy chọn ordinal-aware. Khởi tạo từ **3DINO** để chống thiếu data.

**Hợp đồng bất di bất dịch:** Track 2 **phải xuất ra ViT đẳng hướng, lưới token cố định** để cắm vào DenseBus — cấm backbone phân cấp. Đây là điểm va chạm duy nhất giữa hai đội, chốt sớm.

**Định vị novelty (sống còn):** đóng góp = **DenseBus adapter + chuyên biệt-hóa ordinal KL + tổ hợp pretrain cụ thể** (Vol-JEPA-masking × SIGReg × đa-cỡ trên gối). *Không* nhận "JEPA cho ảnh y tế" (Vol-JEPA chiếm) hay "anatomy masking" (VasoMIM chiếm) làm novelty.

**Lộ trình:** *ngay* — Track 1 chạy trên backbone vanilla tốt nhất hiện có (3DINO/ImageNet-inflate mốc) để paper adapter lăn bánh + dựng bảng backbone-agnostic; *song song* — Track 2 xây ViT-gối; *hợp nhất* — swap backbone vào, kỳ vọng cú nhảy lớn nhất từ in-domain pretrain.

## Sổ rủi ro
1. **Data scale**: OAI ≪ 5.24M của Vol-JEPA → vá bằng init 3DINO + điểm mạnh low-data của LeJEPA + masking khó.
2. **SIGReg trên 3D y tế chưa kiểm chứng** → giữ nhánh EMA (Vol-JEPA) làm phương án an toàn song song.
3. **Saliency sụn khó hơn Frangi-mạch** → bắt đầu từ foreground mask rẻ, leo thang dần.
4. **Trùng novelty với Vol-JEPA** → đẩy đóng góp về adapter + ordinal + tổ hợp.

## Việc còn treo (cho phiên sau)
- Viết **spec pretrain Track 2**: pseudocode masking (foreground → anatomy-bias → đa-cỡ kiểu Vol-JEPA cho knee) + luồng SIGReg + delta.
- Chuẩn bị **discuss LVM-Med** (đã có prompt tách phiên riêng ở tin nhắn trước).
- Chốt **hợp đồng giao diện vanilla-ViT** giữa hai đội.
- Dựng **bảng ablation** (pixel vs latent; random vs anatomy vs multi-scale masking; EMA vs SIGReg; ± cross-scale consistency; dense_mode × attn × loss).
- Cố định **eval hygiene** (checkpoint, linear-probe/few-shot protocol) trước khi phán pretrain.

---

Mở phiên mới với bản này là nắm lại toàn bộ ngữ cảnh. Phiên sau bạn muốn bắt đầu từ đâu — viết spec pretrain Track 2, dựng bảng ablation cho paper, hay chốt phần giao diện backbone giữa hai đội?

2. PHIÊN THỨ HAI
## Tóm tắt toàn bộ phiên

### Bối cảnh dự án
Nhóm HCMUT xây pretrain SSL cho backbone **3D knee MRI**, phục vụ phân loại **KL 0–4** (thoái hóa khớp gối). Kiến trúc: **vanilla 3D ViT đóng băng + adapter DenseBus** (conv dilated + gộp đặc trưng xuyên-layer có trọng số) **+ head ordinal focal-CORN**. Hướng pretrain: **Vol-JEPA** (JEPA predict-in-latent + anatomy/foreground masking) + **SIGReg của LeJEPA** (chống collapse không EMA) + delta riêng (target đa-cỡ, ordinal-aware). Ràng buộc cứng: xuất **vanilla ViT đẳng hướng, lưới token cố định**; cấm backbone phân cấp (Swin/FPN). Compute: GPU 16GB. Nhiệm vụ cá nhân của bạn phiên này: đọc và trình bày **LVM-Med** (NeurIPS 2023).

---

### Phần A — LVM-Med (nhiệm vụ trình bày)

**Cốt lõi.** Reframe contrastive thành **second-order graph matching**: dựng hai đồ thị từ hai view augmented của cả batch, ép solver ghép đôi ra đúng đường chéo trung thực (view $s$ ảnh $i$ ↔ view $t$ ảnh $i$).
- **Vertex affinity** fuse global (cos toàn ảnh sau message-passing) + local (khớp theo vị trí + theo feature), trọng số $\alpha=0.8$.
- **Edge affinity bậc hai:** $c^e_{ia,jb}=\cos(\hat z_i^s-\hat z_j^s,\ \hat z_a^t-\hat z_b^t)$ — so *quan hệ giữa các cặp*, phân biệt được thực thể na ná (điển hình: hai slice 3D liền kề). Đây là đóng góp làm nên tên paper; ablation cho thấy đây là yếu tố quan trọng nhất (bỏ đi Cls tụt $-5.3$).
- **Backprop xuyên solver NP-hard không khả vi** bằng **IMLE**: rung nhiễu Gumbel làm mượt hàm cầu thang + giải hai lần rồi trừ để ước lượng gradient. Loss ngoài là Hamming so lời giải với gold.

**Checkpoint:** ResNet-50 (25.55M) + ViT-B/16-SAM (88.88M) — **đều 2D**. Repo `duyhominhnguyen/LVM-Med`. Chi phí gốc: 16×A100-80GB, batch 3200, 5–7 ngày.

**Đã soạn:** hướng dẫn đọc có trọng tâm (Fig 1–2 trước, §3.2, Algorithm 1, Table 6/5/10, §5 limitations); 4 quan điểm discuss; bộ **7 slide chỉ hình/bảng** (tự nói, 15 phút) + câu mở màn; phiên bản trực giác "dạ hội hoá trang" ít toán.

**Phán quyết cho nhóm:** *chưa thích hợp làm backbone* — 2D, contrastive cần augment (rủi ro trên MRI xám vì crop/blur xoá tín hiệu gai xương), compute bất khả thi với 16GB. **Lấy tư duy, không lấy cỗ máy.**

---

### Phần B — Các đính chính & làm rõ kỹ thuật (dọc phiên)

- **Contrastive vs graph matching:** đính chính phát biểu Slide 1. InfoNCE **đã** mang tính toàn-batch (cạnh tranh qua softmax mẫu số). Cái LVM-Med *thật sự* mới chỉ là **(1) gán cứng một-một** (thay N softmax độc lập) và **(2) ràng buộc bậc hai** — thứ contrastive chuẩn không có. Lưu ý: BYOL/SimSiam/VICReg không có negative nên claim "special case" lỏng với chúng; JEPA còn xa khung matching hơn nữa (predictive, không negative) → củng cố đối lập triết lý của nhóm.
- **$U(1,1)$** = tập ma trận hoán vị: mỗi hàng và mỗi cột tổng = 1 ⇒ luật ghép một-một (song ánh). Nới $\{0,1\}\to[0,1]$ thành ma trận song ngẫu nhiên (bản relax mềm).
- **Cấu trúc công thức GM:** $U(1,1)$ là **miền** (điều kiện dưới argmin), **không** phải số hạng bị trừ. Hai số hạng $-c^v v$ và $-c^e vv$ là **hàm mục tiêu**. Tích $v_{ia}v_{jb}$ = toán tử "VÀ" (cạnh chỉ tính khi cả hai đầu ghép đúng) ⇒ nguồn gốc **bậc hai + NP-hard** (QAP; bỏ nó về Linear Assignment giải được đa thức bằng Hungarian).
- **Dấu trừ + min:** thuần **quy ước** đổi max-similarity (cosine) thành min-cost cho hợp solver — **không** phải do loss. Loss (Hamming) ở tầng ngoài, dạy encoder. Hai phép tối ưu lồng nhau: trong = solver giải ghép đôi; ngoài = loss update mạng.

---

### Phần C — MiM (đào sâu, chuẩn bị thành trọng tâm phiên sau)

- **Kiến trúc thật:** KHÔNG phải vanilla ViT. Là **hybrid conv-stem (MCMAE-style) + FPN**: StrideConv hạ phân giải $H/2\to\dots\to H/16$, channel phình $C\to4C$; transformer chỉ chạy ở scale thô nhất. **Fig. 2 (giàn giáo pretrain) giấu ruột này; Fig. 5 mới là backbone.**
- **StrideConv** = conv stride-2 = downsample có học (trung bình lân cận + bỏ điểm).
- **Encoder vs decoder:** encoder $s(\cdot)$ = backbone giữ lại; decoder $d(\cdot)$ + multi-level reconstruction + cross-level alignment = giàn giáo **vứt sau pretrain**. Cái "map ngược về vị trí" bạn quan sát là việc của **decoder** — thứ bị bỏ khi fine-tune.
- **Vector "gom lại trông hài":** FPN phải project channel (1×1 conv) + resample không gian rồi mới sum ⇒ mỗi vị trí là **chồng chập đa tỉ lệ**, mất nghĩa "1 token = 1 mảnh không gian xác định". Với segmentation là tính năng; với DenseBus là lý do không cắm được.
- **Đính chính lớn (câu hỏi hay nhất):** encoder MiM **không dở** — nó SOTA. Vấn đề là **interface, không phải chất lượng**. Hai cổng tiêu thụ: **cổng UNet/dense-prediction** (hierarchy là tính năng) vs **cổng frozen-adapter** (cần isotropy + nhiều tầng transformer đồng dạng). MiM tuyệt cổng A, bất tương thích cổng B. Không phải "tốt-pretrain-dở-downstream" — mà là hai cách tiêu thụ khác nhau. (Nuance: MiM dùng được LoRA vì LoRA sửa trọng số tại chỗ; DenseBus kén isotropy vì fuse xuyên-layer theo vị trí.)
- **Lớp làm mất chi tiết mịn:** không phải một lớp, mà chuỗi StrideConv — **quyết định nhất là lớp cuối hạ xuống $H/16$ nơi transformer khởi động**, khoá trần độ phân giải định vị ở mức $16^3$ voxel, bào mất gai xương cỡ nhỏ *trước* self-attention. Vanilla ViT chỉ mất một lần ở patch-embed rồi giữ lưới phẳng cố định.

---

### Phần D — EViKO & logic chiến lược

- **EViKO** (bài của chính nhóm): frozen ViT + LLSA + CGPR + 32 prompt token; adapt 2D→3D bằng **mean-kernel inflation + nội suy positional theo depth**. Số: from-scratch 54.27%/62.50κ → init ImageNet-21k 62.34%/76.86κ (init quan trọng khủng khiếp).
- **EViKO không dở:** cố ý chọn **làn PEFT** (frozen isotropic ViT + adapter) vì payoff thật — param-efficiency, chống overfit data ít, interpretability. Isotropy là **phí vào cửa** của làn đó, không phải khiếm khuyết. Nút thắt thật: **init 3D yếu** (ViT-2D thổi phồng, chưa học 3D thật).
- **Kết tinh chiến lược:** nhóm **không đổi làn** sang hierarchical. Giữ làn isotropic + adapter, **thay nhiên liệu**: đổi init 2D-thổi-phồng bằng **vanilla ViT 3D pretrain thật (Vol-JEPA + SIGReg)**. Lấy sức mạnh 3D-SSL kiểu MiM *mà không* vác cấu trúc phân cấp phá adapter.

---

### Hướng đi tiếp (đã tách phiên pretrain khỏi EViKO)
Phiên pretrain sẽ đứng độc lập, tập trung **cấu trúc + tư duy + dùng pretrain có sẵn**. Nhánh rẽ lớn nhất cần chốt trước: **khi tách EViKO, ràng buộc "xuất isotropic ViT" còn giữ không** — giữ thì không gian thiết kế như cũ; nới thì hierarchical/MiM quay lại bàn cân. Các câu hỏi mở: multi-level target không cần hierarchical backbone (cài trong JEPA thế nào); cross-level alignment (contrastive, cần negative) vs SIGReg (không negative) — cộng hưởng hay xung đột; masking foreground/anatomy vs uniform; pretrain có sẵn cắm vào đâu (init / target-teacher / baseline) với ngân sách 16GB.

Khi mở phiên mới, nhắc *"tiếp nối phiên pretrain 3D ViT — JEPA/SIGReg, đã phân tích LVM-Med + MiM, đã tách EViKO"* là mình nối lại đúng mạch.

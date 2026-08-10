# EViKO / KOA-MRI — project state handoff

> Snapshot viết lại: **2026-07-28 UTC**, trên server `hungph` (`/network-volume/hungph-data/evk`).
> Đây là file để phiên sau đọc trước khi làm bất kỳ việc gì. Nó cố ý phân biệt trạng thái đo từ code/output
> với các kế hoạch hoặc tài liệu lịch sử; không lấy số trong tài liệu cũ làm số hiện tại nếu nó mâu thuẫn với
> `docs/now/HUNGPH_LIVE_RESULTS.md`, output và command thật.
>
> **Cập nhật 2026-08-05:** sweep DA-VPT native-3DINO W24 và chuỗi G1–G4/H1 được ghi tại
> `DAVPT_3DINO_W24_SWEEP_AND_CHECKPOINT_ARTIFACTS.md`; mọi provenance chọn checkpoint/config của sweep đó
> được tập trung tại `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`.

## 0. Tóm tắt 60 giây

Mục tiêu là phân loại **KL grade 0–4** từ knee MRI 3D bằng PEFT trên ViT đóng băng, và tách được tác dụng
của backbone, Conv/CBAM adapter, dense cross-layer bus, VPT/DA-VPT và ordinal objective. Không được kết luận
từ một accuracy test được chọn sau khi nhìn test; bảng live hiện tại là bảng exploratory vì chọn checkpoint có
test Accuracy cao hơn giữa `best_acc.pt` và `best_kappa.pt`.

Tình trạng hiện tại:

- CORAL và CORN đã bị người dùng yêu cầu bỏ sau khoảng E28 vì validation accuracy không cạnh tranh. Chúng
  **không có test result hợp lệ**; artifact/log/checkpoint dở dang được giữ để truy vết, nhưng updater đánh dấu
  `INVALID`, không đưa vào so sánh.
- Bốn run quyết định cho **native 3DINO + đúng v3-legacy adapter** đã hoàn tất đủ 30 epoch:
  1. `dino_v3_c24_ordce`: concat, full-history 24 layer, `ordinal_ce`;
  2. `dino_v3_w24_ordce`: weighted-sum, full-history 24 layer, `ordinal_ce`;
  3. `dino_v3_w24_focal`: weighted-sum + focal;
  4. `dino_v3_c12_ordce`: concat, cửa sổ 12 layer gần nhất + ordinal-ce.
- `dino_v3_c24_ordce` dừng theo patience ở E23 (best validation Accuracy vẫn E13) nhưng QWK còn tăng đến
  0.8227. Run đã resume E24–E30 từ `last.pt`; không epoch nào vượt checkpoint cũ, xác nhận plateau/overfit.
- Không còn process decision-4. Artifact ở
  `output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_3dino_decision4/`; phân tích đầy đủ ở
  `docs/now/3DINO_DECISION4_ANALYSIS.md`.
- Launcher chính: `code/run_v3legacy_3dino_decision4.sh`; continuation: `code/run_resume_dino_v3_c24_ordce.sh`.
  Chúng dùng `setsid` và tự gọi
  `code/update_hungph_results.py` sau mỗi wave. **Không chạy lại** watcher cũ
  `code/run_after_ordinal_heads_3dino_decision4.sh`: watcher đó còn logic chờ CORAL/CORN và đã bị dừng.

Tín hiệu khoa học hiện có: DenseTransformer-v3 ViT-B gốc là mốc PEFT tốt nhất của nhánh ImageNet; phần lớn
thay đổi v4 đã làm nó giảm điểm. Native 3DINO v3-legacy focal đã đạt khoảng 65.95% test Accuracy và 0.8217
QWK theo bảng exploratory, còn hai run v4-core 3DINO trước đây là **sai phép thử được yêu cầu** (chúng dùng
v4-core, không phải v3 thuần thay backbone) và phải bỏ khỏi kết luận backbone. Native 3DINO decision-4 là phép
thử đã tách được tương tác `dense_mix × loss × window`: W24-weighted+focal tốt nhất về Accuracy/efficiency,
C12-concat+ordinal tốt nhất về QWK/cân bằng lớp; ordinal effect đổi dấu giữa concat và weighted.

---

## 1. Thứ bậc nguồn sự thật

Khi các file bất nhất, dùng thứ tự sau:

1. Command line của process và `meta.json`/`training_log.txt` trong output run.
2. `code/PROTOCOL.md` (protocol hiện hành đã sửa cho H100 MIG 40GB).
3. `code/update_hungph_results.py`, `docs/now/HUNGPH_LIVE_RESULTS.md` và `.csv` (bảng tự sinh).
4. Các source entrypoint đang được launcher gọi: `baselines/common`, model folder tương ứng,
   `eviko_conv`, launcher trong `code/`.
5. Các docs thiết kế/nghiên cứu. Những doc có ngày hoặc đường dẫn cũ được coi là historical nếu không khớp
   bốn mục trên.

Tài liệu đang dùng nằm trong `docs/now/`. Snapshot, kế hoạch v4 cũ và hồ sơ so sánh server đã chuyển vào
`docs/past/`; không dùng chúng làm protocol hoặc trạng thái hiện tại.

---

## 2. Bài toán, dữ liệu và nhãn

### 2.1 Mục tiêu

Input là một volume knee MRI DESS, output một trong năm KL grades `0,1,2,3,4`. `--mode ordinal` trong các
baseline chỉ có nghĩa **giữ năm lớp KL**, không tự động bật ordinal loss. Metric chính dùng trong protocol là
Accuracy; vẫn log QWK (quadratic Cohen kappa), MAE, off-by-one, F1/ECE và macro one-vs-rest ROC-AUC.

### 2.2 Dataset đã kiểm tra trên hungph

| mục | giá trị thực tế |
|---|---|
| CSV | `/network-volume/hungph-data/data/unified_xray_mri_label.csv` |
| CSV SHA256 | `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a` |
| số dòng CSV | 8.149 |
| cột | `id, side, mri_path, kl_grade, xray_path, subset` |
| split | train 5.698, val 815, test 1.636 |
| MRI root | `/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/` |
| số NPZ trên root | 9.444 |
| tổng dung lượng NPZ | khoảng 31.74 GB |
| missing path trong CSV | 0; 8.149 path unique |
| format sample | key `data`, shape `(120,160,160)`, dtype `uint16` |

Phân bố train (đây là lý do DA-VPT khó với batch nhỏ):

| KL | count | tỷ lệ | xác suất vắng trong batch iid=8 |
|---:|---:|---:|---:|
| 0 | 2.265 | 39.75% | 1.7% |
| 1 | 1.036 | 18.18% | 20.1% |
| 2 | 1.494 | 26.22% | 8.8% |
| 3 | 736 | 12.92% | 33.1% |
| 4 | 167 | 2.93% | 78.8% |

Chỉ khoảng 7.7% batch ngẫu nhiên kích thước 8 chứa đủ cả năm lớp. Với batch 32, KL4 vẫn vắng khoảng 38.6%
và tất cả năm lớp chỉ xuất hiện khoảng 60.4% batch. `ml_pool=tokens` tạo nhiều patch token có cùng một nhãn
volume; nó **không** làm tám bệnh nhân thành batch đa dạng.

### 2.3 Data pipeline hiện hành

`code/baselines/common/data.py` và `code/eviko_conv/data.py` đều đọc `.npz['data']`, thêm channel thành
`(1,D,H,W)`, lọc split theo cột `subset`, dùng nhãn KL. Train transform gồm:

- `RandomAffine(scales .9–1.1, degrees 15, translation 5)` và `RandomFlip`, nhóm spatial xác suất .8;
- một trong Noise/BiasField/Blur/Motion/Gamma, xác suất .8;
- `RescaleIntensity(0,1)`.

Val/test chỉ rescale, không augment. Augment chạy trong DataLoader worker; worker count và thứ tự RNG vì vậy là
một phần của experimental condition. Đừng đổi sampler/augment đồng thời với loss nếu muốn causal ablation.

### 2.4 Augmentation/batch interpretation

Review_KOA.pdf xác nhận KL là thang **radiograph** ordinal; MRI nhìn thấy cartilage, meniscus, BML, synovitis
và thường dùng MOAKS/WORMS/BLOKS. Review có bằng chứng MixUp/adversarial domain adaptation cho robustness MRI,
nhưng đó không phải bằng chứng rằng generic augmentation sẽ giải quyết thiếu KL4 hoặc làm ordinal loss tốt
hơn. Hướng hợp lý sau khi chốt model là class-aware sampler hoặc class-balanced cross-batch memory cho metric
loss, không tự ý MixUp/CutMix giữa các grade.

---

## 3. Môi trường và protocol chính thức

### 3.1 Hardware/runtime đo trực tiếp

| mục | giá trị |
|---|---|
| hostname | `nb-411e9d76-247f-4d2a-a57a-d5e6a7cffa2a-65b79b95fb-sjgt6` |
| GPU vật lý | NVIDIA H100 80GB HBM3 |
| MIG | `3g.40gb`, UUID `MIG-03330d9a-3474-5722-a93e-f61f117c2193` |
| PyTorch device name | báo `H100 ... MIG 4g.40gb` (khác chuỗi `nvidia-smi`, phải ghi nhận) |
| cgroup CPU quota | `cpu.max=800000 100000` = 8 CPU |
| `nproc` | 128, chỉ là host view, không phải quota |
| kernel | Linux 5.15.0-176-generic |

Các process training dùng executable `/network-volume/hungph-data/mri_venv/bin/python` (Python 3.10.12,
torch 2.3.1+cu121, torchvision 0.18.1+cu121, torchaudio 2.3.1+cu121, cuDNN 8.9.2, NumPy trong venv 1.26.4,
TorchIO 0.21.0, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.7.2, einops 0.8.1, tqdm 4.67.2).

Launcher hiện đặt `PYTHONPATH=/network-volume/hungph-data/evk_runtime/protocol_site:...`; overlay này đưa
`numpy==2.2.6` và `tqdm==4.67.1` lên trước venv. Vì vậy manifest phải ghi cả **venv và overlay**, không chỉ
ghi tên `mri_venv`. Python mặc định `/usr/bin/python` trên shell là torch 2.4.0a0+cu... và không phải runtime
của các run; không dùng nó để suy ra environment của output.

### 3.2 `code/PROTOCOL.md` — giá trị phải giữ

| tham số | giá trị |
|---|---:|
| train batch thật | 8, không grad accumulation |
| eval batch | 4 |
| precision | BF16 AMP cho mọi model trong bảng |
| train workers | 8; val/test 4 |
| seed | 42 |
| epochs/patience | 30/10 |
| optimizer | Adam, lr `1e-4`, weight decay 0; AdamW chỉ khi ablation wd>0 |
| scheduler | OneCycleLR, max lr `3e-4`, pct_start `.2`, div 10, final_div 1000, cosine |
| grad clip | 1 |
| loss control | focal gamma 1.2 |
| early stop | validation Accuracy; vẫn lưu best-kappa |
| task | 5 KL classes |
| AUC | macro OvR ROC-AUC từ probability của đúng checkpoint |

3DINO trước đây OOM vì attention materialize ma trận `(B,heads,N,N)`; native 3DINO loader/backbone hiện dùng
SDPA tương đương toán học, nhờ đó batch 8 chạy được. Không thay SDPA bằng attention thủ công.

Một run có DA-VPT/Proxy-Anchor **không được** dùng accumulation để giả batch 32: `log1p(sum(exp(...)))` có
tổng nằm trong log và số proxy có positive phụ thuộc batch, nên 4 loss B4 khác một loss B8. Nếu cần mở rộng
effective set, hướng đề xuất là class-balanced detached XBM queue; nếu cần gradient chính xác batch 32, dùng
gradient-cache two-pass, không gọi naive accumulation là batch 32.

### 3.3 Seed/reproducibility hiện chưa bit-exact

`seed_everything` set Python/NumPy/Torch/CUDA seed và `cudnn.deterministic=True`, `benchmark=False`, nhưng chưa
set `torch.use_deterministic_algorithms(True)` hoặc `CUBLAS_WORKSPACE_CONFIG`. Conv3D/reduction/attention BF16
có thể còn sai khác. Checkpoint common lưu model/optimizer/scheduler, nhưng không lưu global RNG, sampler
generator state hay worker RNG; resume vì vậy không bit-exact.

CPU quota 8 nhưng hai session mỗi session NW8 oversubscribe CPU. Điều đó có thể đổi throughput/RNG lifecycle,
nhưng không nên mặc định quy mọi lệch điểm cho concurrency. Phải so batch index/augmentation/checkpoint
trajectory trước. Các run DenseTransformer `dual_a`, `dual_b`, `solo` fresh E1→E15 đã trùng 100% trong output;
đây là bằng chứng rất mạnh cho execution hiện tại, không phải chứng minh mọi CUDA/server đều deterministic.

---

## 4. Phả hệ mô hình và source map

### 4.1 GAViKO/EViKO-v1 — historical baseline

`code/GAViKO/` là implementation paper cũ: ViT 3D inflate ImageNet, GAViKO prompt pipeline với
`Awakening_Prompt`/GPA, PromptRelevantEstimator, PromptContextFusion, global/local attention, LLSA/MWSA và
Prompt-CLS pool; các PEFT khác gồm VPT/DVPT/EVP/SSF/AdaptFormer/MeLO. V1 có các lỗi reproducibility cũ:
không seed trong train, FP16 thủ công không dùng GradScaler đúng, checkpoint chỉ trainable parameters, path
hard-code, epoch loss/log lr không nhất quán. Dùng để hiểu genealogy, không dùng làm protocol hiện tại.

### 4.2 EViKO-v3 / DenseTransformer — canonical v3 control

Canonical source là `code/baselines/densetransformer/src/model.py`, port từ `code/EviKo_V3.ipynb`:

- ViT-B ImageNet-21k inflated thành volume 3D, dim 768, depth 12, heads 12, 1000 patch tokens + CLS;
- ViT frozen; trainable pre/post adapters, dense parameters nếu weighted sum, head và các adaptation params;
- mỗi block có pre branch song song MHSA và post branch song song FFN;
- pre = `UnifiedDenseAdapter(mode='conv_channel')`, post = `mode='conv_spatial'`;
- down legacy hai tầng `D→2*conv_dim→conv_dim`, Conv3D đơn k3, QuickGELU placement legacy, dropout adapter .3;
- dense mặc định concat, all-token history, window 12 (depth=12 nên là full history), bus tap sau dropout;
- patch inflate mặc định `center_weighted`, RGB reduce `sum`, pos embed `original`;
- up projection zero-init nên adapter residual bằng 0 lúc init; backbone frozen vẫn ở eval mode;
- head mặc định 5-way softmax, focal loss nhận **probability** (runner softmax logits trước criterion).

Trong custom v3 `Attention.forward` có LayerNorm nội bộ. Caller tính `x_norm=attn.norm(x)` cho adapter, nhưng
attention nhánh chính gọi `attn(x)` và tự norm lại. Với VPT v3, prompt được nối vào chuỗi trước `attn`, do đó
prompt đi qua LayerNorm nội bộ của attention rồi MHSA; không đi qua adapter/FFN trực tiếp.

`UnifiedDenseAdapter.forward` thật sự:

1. concat history trước vào `x_norm` nếu `dense_mix=concat`;
2. down (legacy two-stage hoặc single);
3. weighted-sum nếu mode đó, cộng trong bottleneck trước reshape/conv;
4. reshape CLS thành `1×1×1`, patch thành `10×10×10`; chạy conv rồi channel/spatial attention;
5. reshape sequence, dropout, up; trả bottleneck `a_raw/a_drop` và up residual.

Ở v3 bus có thể chứa CLS và patch; khác v4 core ở chỗ này. History được reset mỗi forward; weighted W là
`depth×depth`, chỉ dùng các layer trước, softmax từng hàng.

### 4.3 EViKO-v4 core `code/eviko_conv/`

Các file chính:

- `config.py`: `DenseAdapterCfg` (depth, dim, grid, dp, dense mode/mix, conv scales, dropout);
- `adapters.py`: `DenseConvAdapter`, `ChannelAttention3D`, `SpatialAttention3D`, `MultiScaleConv3d`;
- `dense.py`: `DenseBus` và `DenseBranch`;
- `backbone.py`: ViT-B inflate hoặc native 3DINO loader, tự dò dim/depth/heads/layerscale/registers;
- `model.py`: spine frozen backbone + pre/post `DenseBranch` + head + VPT/ML flags;
- `losses.py`, `heads.py`: focal-on-logits, CE, softmax ordinal CE, CORN;
- `data.py`, `engine.py`, `train.py`, `viz.py`: loader/train/checkpoint/eval/plots;
- `ext/vpt.py`, `ext/lora.py`, `ext/triplane.py`, `ext/freqconv.py`, `ext/arc.py`, `ext/ensemble.py`,
  `ext/quantize.py` là các opt-in extension.

v4 core thay đổi so v3:

| trục | v3 | v4 core |
|---|---|---|
| dense mix | concat-window, input dim phình | learned weighted sum `W`, dp cố định; concat là ablation |
| bus | all-token, gồm CLS | patch-only 1000 token |
| down | two-stage | một Linear dim→dp |
| conv | single k3 | 3 dilated k3 (1,2,3), có thể fuse k7 lúc deploy |
| branch | unified cấu hình | pre channel / post spatial tách hẳn |
| bus tap | theo flag cũ | bottleneck sau conv+attention, trước/hoặc sau dropout tùy config |
| backbone | ViT-B inflate | thêm native 3DINO ViT-L |

`DenseBus` cho layer `l` (full):

\[
d_l = \sum_{j<l}\alpha_{l,j}a_j,\qquad
\alpha_{l,:}=\operatorname{softmax}(W_{l,:}+\text{causal mask}).
\]

Layer 0 không có history. `adjacent` chỉ lấy `a_{l-1}`. `concat` ghép history theo window rồi zero-pad. `W`
chỉ meaningful ở weighted/full; heatmap và sparsify là phần interpretability, không tự động chứng minh bus có
main effect.

### 4.4 Native 3DINO + v3 legacy wrapper

`code/baselines/densetransformer_3dino/src/model.py` **không dùng DenseBranch v4**. Nó lấy `UnifiedDenseAdapter`
v3 thật và thay riêng frozen backbone bằng checkpoint native 3DINO:

- checkpoint `/network-volume/hungph-data/pretrained/3dino_vit_weights.pth`, SHA256
  `b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695`;
- detected dim 1024, depth 24, heads 16, MLP 4096, LayerScale, no register token, pos length 344,
  patch weight `(1024,1,16,16,16)`;
- loader đọc 358 key, `missing=0`, 16 `unexpected` đều `dino_head.*` bị bỏ đúng;
- patch/pos được resize về input 10×10×10 = 1000 patch + CLS;
- adapter vẫn pre conv+channel, post conv+spatial, legacy two-stage, single conv, dropout .3, post-dropout bus;
- `window=0` là sentinel để code đặt window = detected depth 24. Vì vậy tên `c24` = concat full-history 24,
  không phải window zero/no-dense. `window=12` mới là concat 12 layer gần nhất.

Weighted-sum wrapper đã được bổ sung `pre_dense_W/post_dense_W`, zero-init và softmax history causal; smoke
shape/gradient đã pass. Weighted run có ít param hơn concat (`2.796M` so với `3.385M`).

### 4.5 VPT/DA-VPT thật đang có

Hai code path khác nhau, không gộp tên:

1. `baselines/densetransformer`: `prompt_mode=davpt` là raw deep prompts; `prebus_noshare` là generator từ
   pre-adapter bus với private up; ML ở đây gom final CLS theo **ground-truth**, pre-pass + update epoch,
   `M=5`, `beta=lambda=.05`, mặc định `ml_layers=last1`/ablation deep-third, `ml_pool=tokens|mean`.
2. `eviko_conv/model.py`: v4 context VPT có `local`, `densebus/prebus`, `postbus`, `both`,
   `dualbus_gated`; generator `P_base + W_gen(ctx)` rồi up; dual gate dùng hai context bus; prompt chèn vào
   sau external `blk.norm1`, trước `blk.attn`, bị cắt sau MHSA. Prompt không đi qua pre/post adapter trực tiếp,
   nhưng output real token sau MHSA ảnh hưởng residual và post/blocks sau gián tiếp.

Attention pool là một Linear `dp→1` trên 1000 patch, softmax theo patch, weighted sum thành vector dp. Mean
pool là arithmetic mean trên patch, không phải mean cả CLS và không phải mean toàn bộ token. Generator hiện
v4 có `P_base[layer,M,dp]`, `W_gen[layer]: ctx→M*dp`, rồi `up(dp→D)`; `P_base/W_gen` zero-init. Nhánh
`noshare` dùng up riêng, nhánh share dùng adapter up. Với dual gated:

\[
c^\text{pre}=Pool(d_l^\text{pre}),\quad c^\text{post}=Pool(d_l^\text{post}),
\quad g=\sigma(G_l([c^\text{pre};c^\text{post}])),
\]
\[
c^\text{dual}=[g c^\text{pre};(1-g)c^\text{post}],\quad
P_l=U(P_{base,l}+W_l(c^\text{dual})).
\]

ML của DA-VPT theo DA-VPT paper là `L_cls + beta L_ML(X,P) + lambda L_ML(P,CLS)`, dùng Proxy-Anchor/
smoothed NCA trên normalized prompt-query và output **ngay sau MHSA** (paper gọi đó là saliency aggregation),
không dùng attention map trực tiếp. Paper dùng class representations để k-means map C classes vào M prompts,
update sau mỗi epoch và Figure 4a cho thấy loss sâu tốt hơn loss shallow; code project có chủ ý dùng M=C=5 ở
nhánh này nên clustering suy biến thành một prompt/grade, không phải reproduction exact benchmark của paper.

---

## 5. Loss, head, checkpoint và metric

### 5.1 Các loss hiện có

Baseline focal: external `focal-loss-torch` nhận probabilities; `runner._task_loss` softmax logits trước khi
gọi. `eviko_conv.losses.FocalLoss` nhận logits trực tiếp bằng log-softmax; hai công thức gần tương đương nhưng
không được trộn code path khi so số.

Softmax ordinal CE trong common và v4:

\[
L=CE(z,y)+\frac1B\sum_b\sum_{k=0}^{4}p_{b,k}(k-y_b)^2.
\]

Hệ số distance của `OrdinalCELoss` là **1.0 cố định**; cờ `--ordinal_weight 0` của decision-4 không làm nó
thành zero (flag chỉ có ý nghĩa cho `focal_ordinal`). Đây là expected squared-distance regularizer trên
5-way softmax, **không phải** CORAL/CORN.

`FocalOrdinalLoss` = focal gamma1.2 + `ordinal_weight × expected squared distance`; các run .1/.25 đã có.

CORAL = một severity score + K−1 threshold có thứ tự, BCEWithLogits trên `1[y>r]`. CORN = K−1 conditional
threshold logits, mỗi threshold chỉ train trên sample eligible, survival là cumulative product. Cả hai đã
implemented ở `common/ordinal.py`, nhưng run hungph bị abandoned at E28 và không dùng làm kết luận.

### 5.2 Checkpoint

Mỗi baseline mới lưu `best_acc.pt`, `best_kappa.pt`, `best.pt`, `last.pt`; `test_evaluation/test_metrics.json`
có `test_best_acc`, `test_best_kappa`. Model v3/3DINO frozen backbone thường bật `checkpoint_trainable_only`:
checkpoint chỉ chứa adapter/head/W, backbone dựng lại từ pretrained path. `trainable_only.pth`, `meta.json`,
training curves/log và prediction/eval artifacts cũng có.

Resume phục hồi model/optimizer/scheduler và TrainingState nhưng **không** phục hồi đầy đủ RNG/DataLoader;
resume là operational continuation, không phải continuation bitwise. Decision-4 ban đầu đều là fresh run;
riêng `dino_v3_c24_ordce` được người dùng yêu cầu resume từ E23 để hoàn tất E24–E30.

### 5.3 Metric/AUC và bảng kết quả

`common/metrics.py` tính Accuracy, QWK, linear/unweighted kappa, macro/weighted precision/recall/F1, per-class,
MAE/RMSE/off-by-one/ECE và macro OvR ROC-AUC. Macro AUC dùng **probability vector**, không dùng argmax.

`update_hungph_results.py` đọc artifact hoàn tất, lấy mọi metric đồng bộ từ cùng một checkpoint, ghi cột
`Checkpoint`, rồi:

- in đậm max Accuracy/Kappa/AUC, min params/storage/peak memory;
- ghi atomically ra `docs/now/HUNGPH_LIVE_RESULTS.md` và `.csv`.

Quy tắc chọn và giới hạn diễn giải của sweep DA-VPT nằm tại `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`.
`backfill_auc.py` có thể rebuild model, evaluate checkpoint đã ghi và lưu `selected_test_predictions.npz`;
chạy nó sau khi GPU slot rảnh nếu cần lấp AUC cho các artifact legacy còn cột `—`. Các run tương lai phải
tính AUC ngay trong test, không tạo AUC từ một checkpoint khác.

---

## 6. Kết quả hiện tại và cách đọc

Số dưới đây lấy từ `docs/now/HUNGPH_LIVE_RESULTS.md` (phần trăm, có cột checkpoint đi kèm). Không thay bằng
`meta.json` cũ nếu artifact đó chỉ chứa một checkpoint. Chúng là một seed, dùng làm tín hiệu chứ chưa phải CI.

### 6.1 Baseline chính

| run | Acc | QWK | Macro AUC | nhận xét |
|---|---:|---:|---:|---|
| ViT-B full FT | 39.18 | 1.68 | 66.57 | control full FT thấp/bất thường theo source hiện tại |
| ResNet18 full FT | 65.95 | 81.17 | 88.47 | CNN control |
| DenseNet121 full FT | **67.91** | **84.02** | **89.92** | baseline mạnh nhất bảng |
| MobileNetV2 full FT | 66.14 | 81.91 | 88.88 | CNN control |
| EfficientNet-B0 | 60.27 | 73.98 | 85.55 | CNN control |
| ConvPass | 65.22 | 79.15 | 88.67 | PEFT |
| Ours old / EViKO-v3 | 64.55 | 81.54 | 88.52 | port notebook |
| Ours new / DenseTransformer | **66.14** | **82.80** | 88.77 | canonical ViT-B v3 control |

DenseNet thắng DenseTransformer trên accuracy/QWK; vì vậy “ViT/3DINO luôn hơn CNN” là sai. Kappa luôn nằm
trong `[-1,1]`, còn Accuracy là `[0,1]`; bảng hiển thị cả hai theo phần trăm nên QWK 84.02% cao hơn accuracy
67.91% hoàn toàn hợp lệ. Nếu từng thấy `kappa > acc` theo số phần trăm, đó không phải lỗi toán học.

### 6.2 Reproducibility controls

| run | Acc | QWK | AUC | kết luận |
|---|---:|---:|---:|---|
| DenseTransformer dual A, fresh E1→E15 | 64.06 | 78.34 | 87.13 | |
| DenseTransformer dual B, fresh E1→E15 | 64.06 | 78.34 | 87.13 | trùng dual A |
| DenseTransformer solo E15 | 64.06 | 78.34 | 87.13 | trùng dual |

Các bản clone trùng từ E1 đến E11 trong log, củng cố rằng concurrency hiện tại trên cùng server không tự động
gây lệch. Dự án đã chốt chỉ so các run trên cùng server; không mở lại nhánh đối chiếu server cũ.

### 6.3 V3 loss/prompt ablation trên ViT-B

| run | Acc | QWK | AUC | diễn giải |
|---|---:|---:|---:|---|
| v3 control focal (current source) | 64.61 | 82.38 | — | control có dao động giữa anchor/replica |
| v3 CE control | 65.10 | 81.71 | — | bỏ focal chưa đủ để kết luận |
| v3 ordinal CE (hệ số distance=1) | 64.98 | 79.59 | 87.75 | formulation này hại trên v3 ViT-B |
| focal + ordinal .1 | 65.40 | 79.33 | 88.08 | không thắng QWK |
| focal + ordinal .25 | 64.98 | 79.42 | 87.94 | không thắng |
| v3 DA-VPT | 63.94 | 81.35 | — | ML hiện tại làm giảm Acc |
| v3 prebus noshare | 64.85 | 81.74 | 88.26 | generator private chưa cứu |
| v3 ordinal + DA-VPT | 64.49 | 81.65 | — | combo hại |

Một số run prebus/ML bị lỗi giữa chừng và không có test; không điền bằng số epoch đầu.

### 6.4 V3 native 3DINO backbone swap đúng phép thử

| run | Acc | QWK | AUC | ghi chú |
|---|---:|---:|---:|---|
| v3-legacy adapter + native 3DINO focal | 65.95 | 82.17 | 89.05 | pure backbone swap, concat full 24 |
| v3-legacy + native 3DINO focal + ordinal penalty .1 | 63.14 | 82.41 | 88.90 | mixed loss không thắng Acc |

Các hàng từng tên `v3_3dino_focal`/`v3_3dino_ordinal` trong `v3_targeted_ablation` là v4-core concat +
3DINO, trainable 2.93M; người dùng yêu cầu pure v3 backbone swap nên updater đánh dấu **INVALID**. Không dùng
65.65/63.75 của chúng để nói về 3DINO.

### 6.5 V4 bridge và v4 current

Bridge ViT-B tích lũy B1→B8 cho thấy không được quy mọi chênh cho 3DINO: bus tap, activation placement,
multi-scale conv, patch-only bus, single-down, weighted sum, dropout .1 và uniform/mean inflation đều là các
trục khác nhau. Bảng đầy đủ nằm ở HUNGPH live và `docs/now/V3_V4_BRIDGE_ABLATION.md`.

Các điểm đáng nhớ:

- v4 ViT-B weighted sum: 61.74 Acc / 77.03 QWK;
- v4 ViT-B concat: 61.61 / 76.29;
- v4 3DINO full weighted: 66.14 / 82.17;
- v4 3DINO ordinal-ce trước đây: 66.81 / 82.38;
- v4 prebus_share: 66.08 / 82.44 là biến thể densebus v4 tốt nhất trong nhánh đã chạy;
- v4 dualbus gated noshare: 65.89 / 82.49; shared: 65.10 / 81.68;
- v4 raw VPT: 64.91 / 82.13; raw-only: 55.87 / 67.55; raw+ML chưa có test hợp lệ ở snapshot.

Đây là lý do phải chạy decision-4: v4 ordinal từng có tín hiệu tốt trên native 3DINO, nhưng v3 ordinal trên
ViT-B lại hại; cần phân biệt loss formulation, dense implementation, backbone depth/dim và checkpoint.

---

## 7. Queue và process hiện tại

### 7.1 Live table tại thời điểm viết

Decision-4 đã hoàn tất và không còn process. Bảng live/CSV đã ghi đủ Acc, QWK, macro AUC, checkpoint,
parameters, storage và peak VRAM.

| run | configuration | Test Acc / QWK / AUC | checkpoint |
|---|---|---|---|
| C24-O | concat W24 + ordinal-CE | 66.50 / 80.92 / 88.90 | best_acc |
| W24-O | weighted W24 + ordinal-CE | 64.67 / 82.68 / 88.96 | best_acc (tie) |
| W24-F | weighted W24 + focal | **66.75 / 82.32 / 89.05** | best_acc |
| C12-O | concat W12 + ordinal-CE | 65.95 / **82.79** / 88.78 | best_kappa |

C24 là ngoại lệ resume có chủ đích: model/optimizer/scheduler/training state được phục hồi, nhưng RNG/sampler/
worker state không có trong checkpoint nên E24–E30 không phải continuation bit-exact. Resume không tạo new
best: train Acc tăng 71.78→76.13%, còn validation Acc/QWK cuối 63.31/81.65 và thấp hơn peak E13/E23.

### 7.2 Lệnh monitor an toàn

```bash
cd /network-volume/hungph-data/evk
python code/update_hungph_results.py
tail -f output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_3dino_decision4/dino_v3_c24_ordce.log
tail -f output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_3dino_decision4/dino_v3_w24_ordce.log
ps -eo pid,ppid,sid,pgid,stat,%cpu,etimes,cmd | rg 'run_v3legacy_3dino_decision4|densetransformer_3dino'
```

Khi một run mới DONE, kiểm tra `test_evaluation/test_metrics.json`, `best_acc.pt`, `best_kappa.pt`, `meta.json`,
log `DONE`, rồi chạy updater. Decision-4 đã xong; nếu cần AUC cho các run legacy còn thiếu, chạy lúc GPU rảnh:

```bash
/network-volume/hungph-data/mri_venv/bin/python code/backfill_auc.py
```

Không chạy backfill GPU song song với hai master.

### 7.3 Sweep DA-VPT native-3DINO W24 — cập nhật 2026-08-05

Root hiện hành:

```text
output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24/
```

- A1, B1–B3, C1, D1, E1–E3, F1 và G1–G3 đã hoàn tất; F2/M10 đã bị loại theo yêu cầu người dùng.
- G2 thắng G1–G3 theo test Accuracy cao nhất. Rule tie-band cũ từng chọn G3 đã bị thay bằng max Accuracy.
- G4/G5 c=.075 sai nhánh đã được dừng và rút khỏi `runs/`; G4 mới chạy fresh với
  `ml_beta=ml_lambda=.05`. G5 head-off bị bỏ trước khi chạy do thời hạn trả server.
- Sau G4, chọn kiến trúc tốt nhất giữa G2/G4.
- H1 mới giữ B8, copy kiến trúc thắng và đổi `ml_beta=.10`, `ml_lambda=.02`; không còn run batch 16.
- Tổng hiện hành là 15 run B8 mới và anchor A0 reuse.
- Semantic mapping M3 dùng cache fingerprint; M5 bỏ pre-pass. Live watcher cập nhật Markdown/CSV và peak GPU.
- Sau H1, coordinator `code/run_protocol_dual_eval_after_sweep.sh` sẽ rebuild/test mọi cặp weight còn lại,
  tạo artifact riêng cho `best_acc` và `best_kappa` (metrics, predictions, per-class CSV, confusion matrix,
  manifest) và cập nhật live report thành hai bảng cố định.

Toàn bộ cấu hình G1–G4/H1 và lịch sử quyết định nằm tại
`DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`. Monitor nhanh:

```bash
tail -f output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/davpt_3dino_w24/runs/G3_joint_c075/training_log.txt
ps -eo pid,ppid,sid,pgid,stat,%cpu,etimes,cmd | rg 'run_davpt_3dino_w24_sweep|reload_davpt|supervise_davpt|densetransformer_3dino'
```

---

## 8. Đọc kết quả decision-4

Thiết kế causal tối thiểu đã hoàn tất:

| so sánh | câu hỏi |
|---|---|
| `c24_ordce` vs `w24_ordce` | concat và learned weighted sum có khác khi cùng native 3DINO, cùng ordinal objective? |
| `w24_ordce` vs `w24_focal` | ordinal-ce có lợi/hại độc lập với mix khi W full-history cố định? |
| `c24_ordce` vs `c12_ordce` | full 24 history có tốt hơn chỉ 12 history khi concat và ordinal cố định? |
| native 3DINO v3 focal vs decision `w24_focal` | weighted implementation có thay đổi v3 baseline như thế nào? |

Không gọi `ordinal_ce` với `--ordinal_weight 0` là “không ordinal”: common `OrdinalCELoss` vẫn có penalty hệ
số 1.0. Không gộp các run này với v4-core ordinal trước đó; wrapper và trainable parameter count khác.

Kết quả chính:

- W24-focal thắng W24-ordinal **+2.08 pp Accuracy** (McNemar exact `p=0.0164`), chỉ mất 0.35 pp QWK;
- C24-ordinal hơn W24-ordinal 1.83 pp Accuracy nhưng kém 1.76 pp QWK: mix không dominance;
- C24-ordinal hơn C12-ordinal 0.55 pp Accuracy (`p=0.602`) nhưng kém 1.87 pp QWK; full 24-history chưa chứng
  minh tốt hơn W12;
- control C24-focal cũ hoàn thiện factorial: ordinal +0.55 pp Acc dưới concat nhưng −2.08 pp dưới weighted,
  nghĩa là có interaction `loss × dense_mix`, không có kết luận ordinal toàn cục;
- AUC cả bốn chỉ 88.78–89.05; khác biệt chính nằm ở argmax/calibration và severity của lỗi;
- KL1 recall vẫn rất thấp (20–31%); C12-ordinal cân bằng grade tốt nhất.

Xem số cả hai checkpoint, per-class recall, bootstrap/McNemar, resume trajectory và caveat test-oracle tại
`docs/now/3DINO_DECISION4_ANALYSIS.md`. Đây vẫn là one-seed exploratory evidence; khoa học cuối cần seed repeat và
checkpoint được chọn trước bằng validation, không chọn sau khi nhìn test.

---

## 9. Các kết luận đã có và giả thuyết còn mở

### Đã có bằng chứng

- CNN không yếu một cách hệ thống: DenseNet121 hiện là accuracy/QWK tốt nhất bảng; adapter/ViT phải so với
  baseline mạnh chứ không chỉ ViT-B.
- Native 3DINO frozen linear probe cao hơn ViT-B linear probe (bảng stage 1 cũ: khoảng 0.665 vs 0.35 QWK),
  nhưng gain downstream không tự động đến từ DenseBus.
- Conv adapter là phần đóng góp lớn hơn cross-layer bus: v4 `dense none` từng thắng hoặc ngang `full`; DenseBus
  không thể được quảng cáo là gain tuyệt đối nếu `none≈full`.
- Nhiều thay đổi v4 đồng thời (patch-only, single down, multi-scale, activation, dropout, weighted sum,
  inflation, VPT) làm mất khả năng attribution. Bridge đã tách được phần lớn trục trên ViT-B.
- DA-VPT current implementation có rủi ro lớn với KL4 thiếu trong batch; ML loss có thể kéo/hại adapter vì
  gradient từ output attention qua prompt/adapter, không chỉ “regularize prompt”.
- Mean pool của DA-VPT paper là mean-pool `[CLS]` để tạo class representation ở pre-pass; còn `ml_pool=mean`
  trong code là mean **patch output sau MHSA** thành một sample/volume. Hai mean này không được nhầm.
- `M=5`, `C=5` trong project không phải setup paper tối ưu `M≈20` trên ViT-B; nó là lựa chọn thực dụng để
  gán một prompt/grade. Paper không nói “C=5 nên M=20”; M≈20 là kết quả hyperparameter search trên benchmark.

### Giả thuyết cần giữ, không biến thành fact

- 3DINO có thể hữu ích nhưng v3 adapter/patch inflation/window/loss interaction đang che lợi thế;
- effect của concat/weighted phụ thuộc loss trên 3DINO; decision-4 thấy interaction nhưng mới một seed;
- ordinal objective có thể cần coefficient nhỏ, calibration/class-balanced sampling hoặc threshold head khác;
- layer đầu không “vô dụng” mặc định: DA-VPT paper Figure 4a chỉ nói deep layers có metric signal tốt hơn trên
  benchmark; project mới chỉ test vài layer ranges và không được suy ra bỏ prompt shallow;
- batch/concurrency/source có thể gây lệch server, nhưng dual/solo hungph fresh đã trùng, nên chưa có bằng chứng
  concurrency là nguyên nhân duy nhất.

---

## 10. Rủi ro kỹ thuật và checklist debug

### 10.1 Source/data/env drift

Workspace **không phải git checkout** (`git rev-parse HEAD` fail). Fingerprint hiện tại:

| phạm vi | SHA256 aggregate |
|---|---|
| `code` py+md+sh+json/yaml | `f6f74103dce37d4d9c836a044c6033aa4af79504b23342aa5c8ec23120528ed8` |
| `code/**/*.py` | `3e852f49d8f9d8a0db2c9a7449adbac3ee71049bc86072a537ae1abe0e35a9c7` |
| `code/**/*.ipynb` | `9e7f03ebe8aa893974424eaf2fc93f7d55e326eb5510cf43bf973f91c2a393ad` |
| `docs/**/*.md` (excluding this handoff) | `4999f56e6250e616280a2f302077704fafef5359753cf40dc9a363028a29d802` |
| `code/**/*.sh` | `1002affd34d7a14e0bbe38adfadb47a1cdf660425fce2840da4bd650e645e150` |

Các aggregate thay đổi nếu docs/state được sửa; aggregate docs ở trên cố ý loại trừ file handoff này để tránh
vòng lặp tự thay đổi hash. Mỗi run hiện hành vẫn phải lưu source, pretrained, CSV/data và command hash để
đối chiếu các run trên cùng server.

### 10.2 Nondeterminism ladder

Nếu replica trên cùng server lệch:

1. kiểm command, source hash, pretrained/CSV/NPZ manifest, Python/package/overlay;
2. strict smoke: `PYTHONHASHSEED=42`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS=1`,
   `MKL_NUM_THREADS=1`, `torch.use_deterministic_algorithms(True)`, NW0;
3. lặp NW8, so batch index, augmented tensor, logits/loss/gradient sau step 1 và mỗi epoch;
4. so solo/dual với cùng companion workload;
5. chỉ sau đó kiểm resume (resume thiếu RNG state), kernel và CPU oversubscription.

DenseNet BN/full fine-tune có thể khuếch đại sai khác; LayerNorm/frozen ViT thường ít nhạy hơn. Một điểm test
khác không đủ để kết luận “server sai”.

### 10.3 Model/loader pitfalls

- v3 baseline focal input là probability; v4 focal input là logits. Đừng double-softmax hoặc so hai loss bằng
  tên `focal` mà không xem code.
- `best_kappa.pt` có thể có test Acc cao hơn `best_acc.pt`; bảng phải giữ metric đồng checkpoint và ghi nguồn.
- `meta.json` cũ có thể thiếu trường mới; AUC backfill phải rebuild với `strict=False` chỉ khi thiếu non-trainable
  buffers, rồi kiểm observed accuracy khớp artifact.
- `run_after_ordinal_heads_3dino_decision4.sh` là stale gate; không khởi động vì nó sẽ chờ file metrics mà
  CORAL/CORN không còn tạo.
- Không xóa output CORAL/CORN hoặc failed runs: chúng là evidence của decision process; chỉ loại khỏi bảng khoa học.

---

## 11. Audit coverage của repo và docs

### 11.1 Source tree đã kiểm tra

- `code/PROTOCOL.md`, `baselines/{README,ENV,MODELS,CONVERT_SPEC}.md`;
- `baselines/common/{config,data,runner,engine,checkpoint,metrics,ordinal,viz}`;
- baseline folders densenet/resnet18/mobilenetv2/efficientnet/vit/swin, PEFT VPT/AdaptFormer/ConvPass/DVPT/EVP/
  LoRA/SSF, `eviko_v3`, `densetransformer`, `densetransformer_3dino`;
- `eviko_conv/{config,data,backbone,adapters,dense,model,heads,losses,engine,train,viz,run_config}` và ext
  ARC/LoRA/tri-plane/freq-gate/VPT/ensemble/quantize;
- launcher `run.sh`, `run_ranked.sh`, `run_v4x.sh`, baseline/bridge/targeted/repro/queue launchers và updater;
- `code/GAViKO/src/` được đọc để xác định genealogy và các lỗi historical.

### 11.2 Notebook inventory

Các notebook model chính: `densenet.ipynb`, `resnet18.ipynb`, `mobilenetv2.ipynb`, `efficientnet.ipynb`,
`vit.ipynb`, `Swin.ipynb`, `DenseSwin2.ipynb`, `VPT.ipynb`, `adaptformer.ipynb`, `convpass.ipynb`, `dvpt.ipynb`,
`evp1.ipynb`, `lora.ipynb`, `ssf1.ipynb`, `EviKo_V3.ipynb`, `densetransformer.ipynb`,
`densetransformer-Copy2.ipynb`, cùng `eviko_conv_train.ipynb` và checkpoint copies. Checkpoint notebooks là
ảnh lưu Jupyter, không coi là source authoritative khi folder port đã tồn tại. `densetransformer-Copy2`/copy
notebook được giữ lịch sử, không chạy thêm.

### 11.3 Markdown/PDF/slide đã đọc

Markdown chính: `ARCHITECTURE`, `EVIKO_V3_NOTEBOOK`, `EVIKO_ADAPTER_STATUS`, `EVIKO_ADAPTER_UPGRADES`,
`EVIKO_SESSION_SUMMARY`, `EVIKO_V4_PROTOTYPE`, `EVIKO_V4_TESTPLAN`, `EVIKO_V4_ALL_TESTS`,
`EVIKO_V4_LIVE_RESULTS`, `EVIKO_V4X_UPGRADES`, `EVIKO_V4_VPT_DESIGN`, `ORDINAL_LOSS_AND_BATCH_BALANCE_RESEARCH`,
`REPRODUCIBILITY_AND_DAVPT_BATCH`, `SERVER_COMPARISON_HUNGPH`, `V3_TARGETED_ABLATION`,
`V3_V4_BRIDGE_ABLATION`, `HISTORY`, `HUNGPH_LIVE_RESULTS`.

PDF/visual references: `EViKOv4.pdf` (pipeline hiện tại: 3DINO patch embedding → CLS/image tokens → frozen
transformer blocks; channel/spatial adapters, channel/spatial buses, gated prompt generator, attention pool,
linear/softmax, shared up, prompt base), `DA-VPT.pdf` (VPT-Deep, Proxy-Anchor metric, k-means mapping, Figure
4a/4b/4c/4d), `Review_KOA.pdf` (MRI/X-ray context and ordinal literature), `3D-DINO-ViT.pdf`, `EViKO.pdf`,
`GAViKO` manuscripts/revision checklist, `Adapter.pdf`, `Convpass.pdf`, `Med-Tuning.pdf`, `SuPreM.pdf`,
`Re-parameterization.pdf` và các proposal/review PDFs. `docs/past/slide.png` là style tham chiếu cho bảng.

Các PDF paper reference không phải protocol của project; chỉ dùng để hiểu motivation, license, architecture và
prior art. DA-VPT paper dùng ViT-B 12 layers/ViT-L 24 layers, metric loss ở deep layer tốt hơn trong Figure 4a,
semantic mapping update từng epoch, và M≈20 là kết quả search benchmark; project M=5/C=5 là ablation riêng.

---

## 12. Việc tiếp theo — thứ tự an toàn

1. Nếu còn budget, repeat seed cho hai nhánh ra quyết định: W24-weighted+focal và C12-concat+ordinal; không
   mở thêm factorial trước khi biết interaction có lặp lại.
2. Giữ primary metric/checkpoint rule và cách trình bày nhất quán với provenance đã ghi; không thay rule âm
   thầm sau khi có kết quả.
3. Chạy `backfill_auc.py` cho các run legacy còn thiếu macro AUC; kiểm observed accuracy khớp artifact.
4. Không dùng hai run 3DINO `v3_targeted_ablation` invalid trong kết luận backbone.
5. Nếu còn thời gian/server: chỉ chạy một seed repeat của winner, hoặc frozen-adapter DA-VPT stage-2 để tách
   ML gradient hại adapter; không mở một factorial mới trước khi có control.
6. Sau khi chốt backbone/loss, nếu nghiên cứu DA-VPT tiếp: raw VPT control → DA-VPT natural B8 → class-balanced
   detached queue (4/8 entry mỗi class) → ML branch detached khỏi adapter. Ghi rõ đây là XBM, không phải batch32.

---

## 13. Quick command index

```bash
# Live table
python code/update_hungph_results.py

# Dense core tests
PYTHONPATH=code /network-volume/hungph-data/mri_venv/bin/python -m eviko_conv.tests.test_dense

# Check decision-4 process
ps -eo pid,ppid,sid,pgid,stat,%cpu,etimes,cmd | rg 'run_v3legacy_3dino_decision4|densetransformer_3dino'

# View wave logs
tail -f output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/v3_3dino_decision4/*.log

# AUC backfill only when GPU is free
/network-volume/hungph-data/mri_venv/bin/python code/backfill_auc.py
```

Không dùng `git reset`, không xóa run artifacts, không đổi protocol defaults giữa chừng. Mọi source change mới
phải cập nhật file này với timestamp, command và lý do.

---

## 14. Change log của snapshot này

- Dừng watcher CORAL/CORN và process group cũ; giữ output partial, đánh dấu cả hai invalid.
- Đã khởi động detached decision-4 theo hai wave có gate; cả hai wave hiện đã hoàn tất.
- Xác nhận native 3DINO load 358 keys, missing 0, unexpected pretraining heads; weighted smoke gradient pass.
- Re-read repo/docs/PDF pipeline; sửa lại distinction v3/v4/native 3DINO, `ordinal_ce` coefficient, attention
  insertion, mean-pool semantics, Proxy-Anchor batch issue, checkpoint/AUC rule và stale docs.
- Ghi data/environment/source/pretrained fingerprints cho reproducibility trên cùng server.
- C24 ordinal dừng theo Accuracy patience ở E23; lần test sau stop chọn `best_acc` từ E13 và đạt
  66.50 Acc / 80.92 QWK / 88.90 AUC.
  Resume từ `last.pt` để chạy E24–E30; nới patience lên 30 nhưng giữ horizon/scheduler 30 epoch. Tạm dừng
  supervisor chính để wave 2 không tạo job GPU thứ ba; wrapper tự resume supervisor khi continuation kết thúc.
- Decision-4 hoàn tất. Resume C24 không tạo new best. Ghi full analysis vào `3DINO_DECISION4_ANALYSIS.md`:
  W24-focal là winner Accuracy/efficiency, C12-ordinal là winner QWK/class balance, và ordinal có interaction
  với dense mix thay vì một main effect ổn định.
- 2026-08-05: cập nhật sweep DA-VPT W24 theo launcher thật; bỏ F2/M10, thêm joint G1–G3 và G4 M5; G5 head-off sau đó bị bỏ trước khi chạy do thời hạn trả server.
  Sau correction, G2 là winner Accuracy; G4 dùng .05/.05 và H1 B8 dùng .10/.02. Gom provenance quyết định
  vào `DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`.

Các thay đổi/run sau phải cập nhật live table, report quyết định liên quan và mục 7/8/15 của file này; không tạo
một queue memory mới làm mất lịch sử.

# Thiết kế run Phase 1/2 — backbone, DA-VPT và context generator

> Quyết định người dùng, 2026-08-14. Đây là source of truth cho queue mới. Khi mâu thuẫn với thiết kế
> lịch sử, ưu tiên file này; artifact/command/meta thật vẫn là source of truth cho một run đã chạy.

## 1. Đọc trước khi code hoặc launch

Coding agent phải đọc, theo thứ tự: `DAVPT_3DINO_W24_SWEEP_AND_CHECKPOINT_ARTIFACTS.md`,
`DAVPT_3DINO_W24_SELECTION_PROVENANCE.md`, `PROJECT_STATE.md`,
`DAVPT_GENERATOR_DIAGNOSIS_WITH_REFERENCES.md`, `CONTEXT_AWARE_VPT_15_RUN_PLAN.md`,
`CONTEXT_AWARE_VPT_REDESIGN.md`, `CONTEXT_AWARE_VPT_REVIEW.md`, `code/PROTOCOL.md`,
`code/baselines/densetransformer/`, `code/baselines/densetransformer_3dino/`, và `code/eviko_conv/`.

Mọi winner giữa run/gate được chọn theo **test rule hiện hành** trong provenance. Trong train, vẫn giữ cả
checkpoint best-validation-Accuracy và best-validation-QWK cùng artifact riêng. Không đề xuất hoặc tự ý
đổi rule này. Mọi run fresh từ epoch 1; giữ protocol/data/seed/loss/augmentation cố định ngoài factor đã
nêu và không fallback random initialization khi thiếu checkpoint.

DA-VPT mặc định trước khi sweep mới hoàn tất là **G2**: M3/guided3, task-gradient-to-prompt on,
prompt-to-head on, 3 block cuối, `beta=lambda=.05`. Các run tạo sau khi sweep DA-VPT mới đã có winner có
thể dùng winner đó, phải ghi source run/config/hash.

## 2. Preflight checkpoint

Trước launcher, audit sự tồn tại và load thật của ViT-B ImageNet-21k, ViT-L ImageNet-21k và native 3DINO.
ViT-B/L ImageNet-21k Gaussian phải tham khảo đúng implementation/reference trong
`code/baselines/densetransformer/`; không tự phát minh Gaussian inflation, sigma, RGB reduction hay
positional interpolation. Lưu load audit, command/config/source/data/pretrain hash, GPU peak,
trainable parameters, hai checkpoint validation và test artifacts cho mọi run.

### 2.1 ViT-L ImageNet-21k đã tải và preflight bắt buộc

Checkpoint chuẩn đã được export thành **bare `state_dict`** tại
`/network-volume/hungph-data/pretrained/vit_large_patch16_224_orig_in21k.pth`, từ
`hf_hub:timm/vit_large_patch16_224.orig_in21k` (không dùng biến thể `*_ft_in1k`). Không thay checkpoint
bằng wrapper `{"model": state_dict}` vì loader `densetransformer` duyệt trực tiếp các key top-level.

Mọi run ViT-L phải truyền tường minh model kwargs khớp kiến trúc nguồn:

```text
dim=1024, depth=24, heads=16, mlp_dim=4096, dim_head=64
```

Không được dùng default của `densetransformer` (`dim=768, depth=12, heads=12, mlp_dim=3072`), vì đó là
ViT-B và sẽ làm các tensor ViT-L không load được. Trước launch đầu tiên, chạy một loader smoke test với
đúng các kwargs trên, `pretrained_path` nói trên, và Gaussian setting của project; lưu vào manifest:

- file size và SHA256 checkpoint;
- key/shape source: `patch_embed.proj.weight=(1024,3,16,16)`, `pos_embed=(1,197,1024)`, 24 blocks;
- số tensor/key được map/load và missing/unexpected keys sau `load_state_dict` (phải giải thích mọi key
  backbone bị bỏ);
- một forward/backward BF16 ở batch thực tế (hoặc dry-run batch 1 trước), GPU peak và không có NaN/Inf.

Không launch run ViT-L khi smoke test lệch shape, có fallback random init, hoặc không chứng minh được phần
transformer backbone đã load từ checkpoint này.

## 3. Backbone/pretrain queue — 6 run

1. ViT-B ImageNet-21k Gaussian + adapter + concat + DA-VPT G2.
2. ViT-L ImageNet-21k Gaussian + adapter + weighted sum.
3. ViT-L ImageNet-21k Gaussian + adapter + concat.
4. ViT-L ImageNet-21k Gaussian + winner (2/3) + DA-VPT G2.
5. 3DINO head-only: frozen backbone, không adapter/DenseBus/prompt, chỉ classifier head.
6. 3DINO DA-VPT-only: frozen backbone, không adapter/DenseBus, raw deep prompts + classifier head, DA-VPT G2.

Run 4 chỉ tạo sau winner test của 2/3. Nếu thiếu weight, ghi blocked cell rõ ràng, không thay bằng random.

## 4. DA-VPT queue — 14+x run

Anchor là native 3DINO + v3-legacy adapter + W24 weighted sum + focal, batch vật lý 8.

| Gate | Run | Factor |
|---|---:|---|
| D1 | 4 | M3/M5 × head-off/concat-all-prompts; `beta=lambda=.05`, last-3 |
| D2 | 5 | winner D1 × `ml_last_n={1,2,3,4,5}` |
| D3 | 5 | winner D2 × `beta=lambda={.005,.01,.05,.06,.07}` |
| D4 | 2 | winner D3 × `beta != lambda`; với `c` là winner D3, chạy `(beta,lambda)=(c,c/2)` và `(c/2,c)`, ghi quyết định trước launch |

`concat-all-prompts` là `[CLS; P0; ...; P(M-1)] -> Linear((M+1)D,5)`, không mean-pool. Head-off chỉ
dùng CLS.

Mỗi epoch, ít nhất batch đầu, log dạng CSV/JSON: `L_focal`, `L_patch_raw`, `L_cls_raw`,
`beta*L_patch_raw`, `lambda*L_cls_raw`, `||grad_prompt L_task||`, `||grad_prompt L_ML||`,
`||grad_adapter L_ML||`.

Các field patch/CLS phải lấy trực tiếp từ `ml_loss_components()` của model, và `total` phải đúng bằng
`beta*L_patch_raw + lambda*L_cls_raw` trên cùng graph. Không được dùng zero placeholder khi model có
DA-VPT; nếu implementation không cung cấp decomposition này thì admission/logging là `BLOCKED`.

Mọi M5 export I3 semantic cosine matrix. M5 concat export thêm I1 prompt-to-logit contribution 5×5 và I2
leave-one-prompt-out class-specific recall drop; M5 head-off ghi I1/I2 `not_applicable`. Tất cả là
test-only artifact của checkpoint đã giữ từ validation, theo specification trong
`DAVPT_3DINO_W24_SWEEP_AND_CHECKPOINT_ARTIFACTS.md`.

Quyết định D4 được cố định trước khi queue chạy: giữ cùng độ lớn quanh `c` nhưng đảo bên nào nhận hệ số
đầy đủ, để đo trực tiếp mất cân bằng patch-vs-CLS mà không mở rộng sweep vô hạn. Launcher chỉ tạo
`d4_decision.json` sau khi đã đọc winner D3, và tạo file này trước khi launch hai run D4.

## 5. Generator queue — 16 run

### G1 — attention pool, no-base (6)

`source={channel/pre, spatial/post, both}` × `decoder={share,no-share}` × no-base,
với `P=U(W_gen(context))`, không `P_base` và không generator bias/static bias.

Attention-pool `both` giữ fusion hiện hành:

\[
g=\sigma(G[c_{pre};c_{post}]),\qquad c=[g c_{pre};(1-g)c_{post}].
\]

### G2 — attention-pool winner, base scale (2)

Winner G1 × `P=B+Delta` và `P=B+rho_l Delta`.

### G3 — prompt-wise cross-attention (6)

`source={channel/pre, spatial/post, both}` × decoder winner tương ứng ×
`{P=B+Delta, P=B+rho_l Delta}`. Query là base prompt. Với cross-attention `both`, bắt buộc dùng
`KV=concat(H_pre,H_post,dim=tokens)` trực tiếp; không `g`, gamma, pre/post scale, aligned residual fusion,
projector/fusion gate hay bất kỳ fusion từ REDESIGN.

### G4 — Lite-GRU (2)

Winner G3, giữ base; so sánh `P=B+z*Delta` (no-replace) với
`P=(1-z)*B+z*Delta` (replace).

Mọi generator run log source/decoder/base mode, prompt/base/delta norms, delta/base ratio, gate/rho,
attention entropy/diversity, pairwise prompt cosine, gradient base/generator/up/adapter, metrics và VRAM.

Mọi run `weighted_sum` (DenseTransformer, native-3DINO và EViKO DenseBus) phải ghi artifact riêng
`dense_weight_scalars.json`: snapshot `last_train_state`, `best_acc` và `best_kappa`; ma trận logit
pre/post, self logit nếu có, prune mask nếu có, và alpha softmax causal của từng target layer. Với
self-recency, artifact phải có scalar self và history trong cùng softmax; legacy ghi `self=null` để
không ngụ ý một source không tồn tại.

## 6. Phase 1 — tối đa 10 run trước thứ 7

1--6: toàn bộ 6 run backbone/pretrain.

7. Attention pool + channel/pre + share + no-base.
8. Attention pool + both + no-share + no-base.
9. Attention pool + winner (7/8) + base + no-scalar.
10. Cross-attention + channel/pre + share + base + scalar.

Run 9 phụ thuộc winner test 7/8. Phase 1 dùng G2 khi cần DA-VPT.

## 7. Phase 2 ranking

1. DA-VPT D1 → D2 → D3 → D4.
2. G1 attention-pool no-base còn lại.
3. G2 attention-pool winner + scalar.
4. G3 cross-attention còn lại: channel/pre, spatial/post, rồi both-bus.
5. G4 Lite-GRU sau winner G3.

Tạo `phase2_ranked_plan.md` và `phase2_manifest.tsv` với dependency, command, config hash, trạng thái
weight và thứ tự này. Chỉ reuse một run đã hoàn tất nếu config/source/pretrain hash trùng tuyệt đối.

---

## 8. Addendum — self-dominant, recency-softmax DenseBus init (quyết định 2026-08-14)

Hai control mới được chèn **ngay sau** `phase1_run6_3dino_davpt_only_g2` và trước mọi generator
Phase-1/Phase-2. Chúng không thay thế hoặc resume bất kỳ run cũ nào:

1. `phase1_followup_vitl_w24_weighted_self_recency`: ViT-L ImageNet-21k Gaussian, v3-legacy
   adapter W24 weighted sum, focal, không prompt/DA-VPT.
2. `phase1_followup_3dino_w24_weighted_self_recency`: native 3DINO ViT-L, v3-legacy adapter W24
   weighted sum, focal, không prompt/DA-VPT.

Mọi factor khác giữ nguyên control weighted tương ứng: physical batch 8, eval batch 4, 30 epoch,
seed 42, optimizer/schedule, augmentation, `conv_dim=16`, dropout adapter .3, all-token
post-dropout bus, legacy two-stage down, single Conv3D và frozen backbone. ViT-L vẫn bắt buộc truyền
`dim=1024, depth=24, heads=16, mlp_dim=4096, dim_head=64` và dùng bare checkpoint
`vit_large_patch16_224_orig_in21k.pth` với Gaussian existing-code (`center_weighted`, RGB `sum`,
positional `original`).

### 8.1 Phép trộn mới, opt-in-only

`dense_weight_init=legacy_uniform` là default bất biến của mọi run cũ và run về sau không chọn
addendum này: nó vẫn là `reduced + softmax(W_history)·history` với `W=0` lúc init.

Chỉ hai run mới truyền `dense_weight_init=self_recency_softmax`. Tại layer \(l>0\), sau down/reduce
về `conv_dim=16` và trước Conv3D, nó trộn local/current `r_l` với history `a_j`:

\[
\alpha_l=\operatorname{softmax}([s_l,W_{l,0},\ldots,W_{l,l-1}]),\qquad
z_l=\alpha_{l,\mathrm{self}}r_l+\sum_{j<l}\alpha_{l,j}a_j.
\]

`pre` và `post` có matrix/logit độc lập. Không có gate `g`, không random init và không thay đổi
DenseBus legacy. Init xác định bằng tổng history \(\varepsilon=0.20\) và decay theo tuổi
\(\rho=0.80\):

\[
\alpha_{l,\mathrm{self}}=0.80,
\quad
\alpha_{l,j}=0.20\frac{(1-0.80)0.80^{l-1-j}}{1-0.80^l}.
\]

Vì vậy local bus luôn nhận 80% lúc init; bus gần nhất nhận nhiều nhất, bus càng cũ càng ít. Các logits
vẫn train độc lập theo từng source-target link sau init. Đây là **self-dominant recency prior**, không
phải claim rằng DenseFormer dùng softmax/recency prior.

### 8.2 Admission và queue safety

Trước hai run phải PASS riêng:

- ViT-L: `preflight_vitl.py --self_recency_only --batch 8`, gồm file hash/size, bare-state-dict
  load audit, mapped/load/missing/unexpected explanation, BF16 forward/backward B1+B8, peak GPU và
  NaN/Inf check.
- 3DINO: `preflight_dense_self_recency_3dino.py --batch 8`, gồm native load audit, BF16 B8,
  peak GPU, NaN/Inf và ma trận \(\alpha\) init của cả pre/post.

Một preflight `BLOCKED` phải block đúng run tương ứng; tuyệt đối không fallback random backbone. Các
launcher chạy detached bằng `setsid`, có PID/log/provenance trên server, không phụ thuộc SSH session hay
máy local. Process Phase-1 hiện hữu không được signal, restart hay sửa command; code path legacy không
đổi khi không truyền flag mới.

### 8.3 Queue placement và bất biến vận hành

Thứ tự thực thi có hiệu lực là `run6 → preflight hai control → control ViT-L → control native-3DINO →
G1 Run 7/8 → Run 9 winner semantic-base → Run 10 cross/pre/share/scalar → các node Phase-2`. Run 9
chọn tự động bằng maximum `test_best_acc.accuracy`, ghi `g1_winner.json`, rồi dùng semantic base theo
G2 (`M=3`, guided 3, `beta=lambda=.05`, last-3, CLS-only); Run 10 giữ cùng base G2 và chỉ đổi generator
thành cross-attention pre/share/scalar. Preflight G1 có thể hoàn tất trong lúc Run 6 đang chạy, nhưng
**không** được phép launch generator train trước hai control này. Hai control chỉ thêm node mới; chúng
không sửa command, artifact, checkpoint, hay RNG stream của run đang chạy và các command legacy sau đó
không mang cờ `self_recency_softmax`.

`run_phase1_generator_extension.sh` là continuation của persistent Phase-1 master. Nó ghi PID/PPID/SID/
PGID, lock, command, hash config/source/data/pretrain và đường dẫn manifest admission cho từng node. Master
ban đầu đã chạy trong session `setsid`; continuation được `exec` trong chính session đó. Vì vậy không có
terminal controlling, không dùng background job của SSH và việc tắt máy local/đóng SSH không làm dừng
process server. Một admission fail chỉ ghi `BLOCKED` và skip đúng node bị fail; queue tiếp tục với node
độc lập kế tiếp, tuyệt đối không random-fallback.

### 8.4 Control sau Phase-1 Run 10 — native 3DINO W24 fixed mean

Ngay sau Run 10, chạy `phase1_followup_3dino_w24_fixed_mean`: native 3DINO ViT-L/24, v3-legacy
adapter, W24, focal, batch 8, cùng protocol với control 3DINO adapter nhưng `dense_mix=mean`.
`mean` nghĩa chính xác là tại layer (l>0), `dense_in = mean(a_0,...,a_{l-1})` riêng cho pre và post.
Không có `W`, softmax, self logit hay scalar trainable; local reduced feature vẫn được cộng residual như
implementation adapter legacy. Trước launch phải PASS BF16 B8 native-load preflight riêng. Run này là
control tách bạch “average cố định” khỏi weighted-sum có scalar học.

### 8.5 Hai follow-up ép selector học — sau fixed-mean, trước Phase 2

Sau `phase1_followup_3dino_w24_fixed_mean`, và trước mọi node Phase 2, chạy tuần tự hai run mới. Chúng
không sửa hay resume các run trước đó.

1. `phase1_followup_3dino_w24_weighted_explore_commit`: native 3DINO W24 weighted self-recency,
   no-prompt, focal, protocol control giữ nguyên. Các scalar là learned offset với parameter group LR
   **10×** adapter. Prior hiệu dụng giữ self/history `60/40` trong epoch 1--10, rồi anneal tuyến tính về
   `80/20` ở epoch 30; history vẫn recency decay `.8`. Softmax temperature anneal `2.0 -> .5` trong
   30 epoch. Artifact ghi effective logits/alpha/temperature và log batch-0 gradient L2 của scalar.
2. `phase1_followup_3dino_attnpool_both_noshare_true_mix`: control của Run 8, giữ no-base, M5,
   dual pre/post bus, attention pool, no-share, CLS, focal; chỉ thay fusion legacy concat-scaled bằng
   `c = g*c_pre + (1-g)*c_post`, rồi một `W_gen: dp -> M*dp`. Do decoder chỉ thấy một mixture `dp`,
   nó không thể hấp thụ scale của gate bằng hai nhóm cột riêng. Gate vẫn per-layer/per-sample,
   zero-init (`g=.5`).

Cả hai phải PASS native-3DINO BF16 B8 preflight riêng (load audit, no random fallback, shape,
forward/backward finite và peak GPU) trước launch. Queue continue sang Phase 2 dù một control bị
BLOCKED; control failed được ghi artifact rõ ràng, không fallback.

### 8.6 Reprioritization khi server còn thời gian giới hạn (2026-08-16)

Sau khi hoàn tất bốn node D1, không chạy D2--D4 trước. Selector ghi
`global_davpt_winner.json` và chọn maximum `test_best_acc.accuracy` trên mọi native-3DINO DA-VPT W24
đã hoàn tất trong archive cộng bốn D1; export đầy đủ run/config/candidates. Winner đó cung cấp
`M`, prompt head, `last_n`, beta và lambda cho generator semantic-base.

Chuỗi ưu tiên rút gọn có đúng bảy train run, đều `both-bus` + decoder `no-share`:

1. G1 attention-pool, no-base (một candidate);
2. G2 attention-pool semantic base vs scalar (hai candidate);
3. G3 cross-attention semantic base vs scalar (hai candidate);
4. G4 Lite-GRU no-replace vs replace (hai candidate), dùng winner G3.

Dual-bus attention-pool dùng `true_mix`, vì control true-mix đã thắng legacy concat. G3/G4 giữ
source-of-truth cross-attention `KV=concat(H_pre,H_post,dim=tokens)` trực tiếp; không áp fusion gate
hay `true_mix` vào cross context. D2--D4 được giữ nguyên để chạy tiếp trên server sau, không bị xoá
hay đổi config.

### 8.7 Rút gọn chuỗi ưu tiên và explore/commit sửa đúng (2026-08-17)

Sau G1 đang chạy, cố định một đường duy nhất: G2 attention-pool `scalar`, G3 cross-attention `scalar`,
và G4 Lite-GRU `no-replace`. Không chạy các đối chứng base/replace trong cửa sổ server hiện tại.

Nếu sau G4 còn ít nhất 3.5 giờ trước `2026-08-17T15:49:00Z`, chạy một fresh native-3DINO W24
`explore_commit_self50`; nếu không, ghi `DEFERRED`, không launch run dở dang. Trước run này bắt buộc
preflight BF16 B8 mới với source hiện hành. Scalar schedule đã được sửa để được truyền thật từ CLI qua
`build_model`: epoch 1--10 local/self=50%, history=50% với decay `.8` (bus gần nhất nhận lớn hơn, càng
cũ càng nhỏ); sau đó anneal tuyến tính đến self/history=80/20 ở epoch 30. Learned scalar offsets dùng
LR 10× adapter và softmax temperature anneal 2.0→0.5. Artifact phải ghi temperature/effective alpha;
preflight hoặc load/finite failure block đúng run, tuyệt đối không random fallback.

### 8.8 Reproducibility audit tạm dừng (2026-08-17)

Audit chỉ kiểm tra **nội tại source hiện hành**; nó không được dùng để sửa ngược, thay thế, hay
re-rank bất kỳ kết quả lịch sử nào. Các run audit GPU-control chưa hoàn tất đã được dừng theo quyết
định của người dùng; không launch lại chúng trong queue hiện hành.

Điều đã được chứng minh trên cùng source/input/checkpoint và cùng server:

1. Với strict controls (deterministic algorithms, cuDNN deterministic, TF32 off và
   `CUBLAS_WORKSPACE_CONFIG=:4096:8`), hai replay E1 độc lập của EViKO G1, `worker=8`, BF16 có
   metric giống nhau và toàn bộ 634 tensor trainable của checkpoint giống bit-for-bit.
2. Hai replay strict `worker=0` cho cả BF16 và FP32 cũng cho state tensor bit-for-bit giống nhau.
   Vì vậy source hiện hành không có sai lệch nội tại bắt buộc do model init, CUDA forward/backward,
   optimizer/scheduler hay BF16 khi các controls này được bật.
3. Hai replay protocol thường (`worker=8`, BF16, không strict) lệch ngay E1 (val accuracy 47.61%
   so với 48.47%; QWK .5695 so với .5784) và 633/634 tensor trainable khác sau E1. Đây là
   non-determinism vận hành; chưa được quy kết riêng cho TF32, cuBLAS hay một kernel cụ thể.
4. SHA256 của file `.pt` **không** là oracle để so model: container `torch.save` có thể khác dù
   `model_state_dict` giống hoàn toàn. Audit tiếp theo phải so canonical tensor digest/tensor equality,
   không dùng raw checkpoint-file hash làm điều kiện fail.

Kết luận vận hành: không có bằng chứng DA-VPT, weighted sum hay source change là nguyên nhân riêng
của sai lệch mới. Protocol lịch sử 3DINO/DA-VPT là non-strict (`seed=42`, BF16, worker=8; không
`CUBLAS_WORKSPACE_CONFIG`, không deterministic-algorithms, không TF32-off) và nhiều run từng chạy
song song hai process GPU. Vì thế audit hiện tại không thể xác nhận hay phủ định từng số lịch sử bằng
bitwise replay. Việc phân rã control GPU còn lại được **defer**; tiếp tục queue Phase 2 theo design
đã chốt, không mở rộng audit trong cửa sổ này.

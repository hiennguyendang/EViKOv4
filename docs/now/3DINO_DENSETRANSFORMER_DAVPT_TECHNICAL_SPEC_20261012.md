# EViKO technical specification: native 3DINO, v3 adapters, DenseBus and DA-VPT

> Status: technical source-of-truth note for the current native-3DINO family.
> Written: 2026-10-12.
> Scope: the model implemented by 'code/baselines/densetransformer_3dino/',
> especially 'DenseTransformer3DINO', its v3-legacy adapters, DenseBus and the
> raw DA-VPT-inspired prompt path.

This document describes the computation graph in the repository. It does not
claim that every graph named “DA-VPT”, “EViKO-v4”, “ViaPT” or “Lite-GRU” is the
same model. The source code and run artifacts remain the final authority when a
configuration-specific detail differs from this note.

## 1. Model identity

The canonical model is:

~~~
MRI volume
  -> frozen native 3DINO ViT-L/24
  -> 24 trainable v3-legacy pre/channel adapter bypasses
  -> 24 trainable v3-legacy post/spatial adapter bypasses
  -> optional causal DenseBus between same-type adapters
  -> optional raw deep DA-VPT-inspired prompts inside MHSA
  -> frozen final LayerNorm
  -> trainable 5-way KL classifier head
~~~

The adapter branches do not replace the frozen Transformer attention or MLP.
They produce residuals that are added to the main token stream. The canonical
native-3DINO configuration is therefore a frozen ViT-L/24 backbone plus a
parameter-efficient residual adaptation system, not a fully fine-tuned 3DINO.

The following names must remain separate:

| Name | Meaning in this repository |
|---|---|
| Native 3DINO | The frozen native 3D ViT-L/24 pretrained checkpoint loaded by 'build_3dino_backbone'. |
| v3-legacy adapter | 'UnifiedDenseAdapter' configured as 'conv_channel' before MHSA and 'conv_spatial' after MHSA. |
| DenseBus | Causal history of reduced adapter features passed between layers. There are independent pre and post buses. |
| Raw DA-VPT | Learned per-layer prompt tokens concatenated with image tokens for joint frozen MHSA. |
| EViKO-v4 context VPT | A different 'code/eviko_conv/' implementation with generated context, semantic base prompts and optional cross-attention. |
| Generator/Lite-GRU | The no-adapter image-token branch in 'src/generator.py'; it is a project hybrid, not the canonical adapter model. |
| ViaPT C3 | The no-adapter hybrid in 'src/viapt_model.py'; it has three image-conditioned prompts and two static metric prompts. |

## 2. Tensor geometry and symbols

The current native 3DINO loader expects an MRI tensor with shape:

~~~
image: (B, 1, 120, 160, 160)
~~~

The native 3D patch embedding uses kernel and stride '(12, 16, 16)':

~~~
120 / 12 = 10
160 / 16 = 10
160 / 16 = 10
~~~

Therefore the volume becomes a cubic patch grid of '10 x 10 x 10 = 1000'
patch tokens. One learned CLS token is prepended, so the Transformer sequence
has 'N = 1001' tokens.

| Symbol | Value | Meaning |
|---|---:|---|
| 'B' | physical batch, normally 8 | Number of MRI volumes in one optimizer step. |
| 'L' | 24 | Number of native 3DINO Transformer blocks. |
| 'D' | 1024 | Backbone token dimension. |
| 'H' | 16 | Attention heads. |
| 'D/H' | 64 | Per-head dimension. |
| 'F' | 4096 | MLP hidden dimension. |
| 'N_p' | 1000 | Number of patch tokens. |
| 'N' | 1001 | Patch tokens plus CLS. |
| 'd_p' | 16 | Adapter bottleneck / DenseBus channel dimension. |
| 'M' | usually 5 | Number of raw deep prompts in the standard DA-VPT-inspired path. |

The patch sequence is ordered consistently with the 3D convolution output. It
is reshaped from '(B, 1000, d_p)' to '(B, d_p, 10, 10, 10)' for the adapter's
3D operations, then restored to the token sequence.

## 3. Native 3DINO checkpoint and frozen backbone

### 3.1 Loading contract

'code/eviko_conv/backbone.py' performs the native checkpoint conversion. It:

1. unwraps common containers such as 'model', 'state_dict', 'teacher',
   'student' and 'module';
2. removes common prefixes, including 'teacher.backbone.';
3. flattens DINO 'block_chunks' into 'blocks.0', 'blocks.1', ...;
4. detects 'D', depth, MLP width, LayerScale and register-token count from the
   checkpoint itself;
5. builds 'InflatedViT' with the detected architecture;
6. resizes the patch kernel to '(12,16,16)' when necessary;
7. interpolates positional embeddings to the target 1000-patch grid;
8. omits source-only register tokens, mask tokens and classifier tensors;
9. loads the resulting state with 'strict=False', while recording missing,
   unexpected and omitted keys in 'pretrain_load_audit'.

The loader explicitly records 'backbone_random_fallback=False'. A missing
checkpoint, shape mismatch or random fallback is not an acceptable scientific
run. The resolved checkpoint path and SHA256 must be stored in the run
manifest.

### 3.2 Backbone architecture

The detected native model is ViT-L/24:

~~~
patch_embed.proj: Conv3d(1, 1024, kernel=(12,16,16), stride=(12,16,16))
blocks: 24 x {
    norm1 -> MHSA -> LayerScale(ls1)
    residual is assembled by the wrapper
    norm2 -> MLP(1024 -> 4096 -> 1024) -> LayerScale(ls2)
}
norm: final LayerNorm(1024)
~~~

The block class intentionally does not assemble the residual itself. The
wrapper owns the residual order so it can insert the pre and post adapter
branches at exact positions.

### 3.3 Attention memory implementation

'eviko_conv.backbone.Attention' computes attention using:

~~~
torch.nn.functional.scaled_dot_product_attention(q, k, v)
~~~

This is mathematically the ordinary no-mask, no-dropout scaled dot-product
attention for this use, but it avoids materializing the full
'(B, H, N, N)' attention matrix. With 'N ~= 1001', 'H = 16' and 24 blocks,
materializing that tensor is the historical cause of the native-3DINO OOM on
the 20GB environment. Restoring explicit 'q @ k.T' attention changes the
resource contract and is not allowed for the current queue.

### 3.4 Frozen state

'DenseTransformer3DINO.__init__' sets 'requires_grad=False' for every
parameter in 'self.backbone'. Its overridden 'train()' method immediately puts
the backbone back into evaluation mode. Consequently, the following are
frozen in the standard PEFT runs:

- 3D patch embedding;
- CLS token and positional embedding;
- every 'norm1', attention 'qkv', attention projection, 'norm2' and MLP;
- native LayerScale parameters;
- final backbone LayerNorm.

The frozen backbone is rebuilt from the declared pretrained path when a
trainable-only checkpoint is loaded. A trainable-only checkpoint is therefore
not portable without the exact pretrained checkpoint and loader code.

## 4. Exact Transformer block computation

Let 'x_l' be the token sequence at the beginning of block 'l', with shape
'(B,N,D)'. Let 'a_pre,l' and 'a_post,l' be the reduced bus outputs, each with
shape '(B,N,d_p)' under the current 'dense_token_scope="all"'. Let 'u_pre,l'
and 'u_post,l' be the up-projected residuals with shape '(B,N,D)'.

The canonical block is:

~~~
u_l = Norm1_l(x_l)

(a_pre,l, u_pre,l) = PreAdapter_l(u_l, history_pre)

attention_l = MHSA_l(u_l)                         # no raw prompts
or
attention_l = MHSA_l([Norm1_l(P_raw,l); u_l])     # raw DA-VPT enabled
               keep only the image-token slice

attention_l = LayerScale1_l(attention_l)
x'_l = x_l + attention_l + u_pre,l

v_l = Norm2_l(x'_l)
(a_post,l, u_post,l) = PostAdapter_l(v_l, history_post)

mlp_l = MLP_l(v_l)
mlp_l = LayerScale2_l(mlp_l)
x_{l+1} = x'_l + mlp_l + u_post,l
~~~

The post adapter sees 'Norm2(x'_l)', before the MLP is evaluated, but its
residual is added after the MLP residual. This distinction matters: the post
adapter is not simply “a convolution after the MLP”. It is a parallel bypass
conditioned on the normalized post-attention state.

The histories are updated after each adapter call and truncated to the active
window. In the native wrapper, 'window=None' or command-line '--window 0'
means the detected full depth, so it means W24 for native 3DINO. It does not
disable DenseBus. To disable the adapter graph, use 'adapter_mode="none"'.

After the final block:

~~~
x_final = backbone.norm(x_L)
logits = head(x_final[:, 0])
~~~

The default classifier consumes only the final CLS token. If
'last_prompt_to_head' is enabled in a raw-prompt run, the final prompt outputs
are normalized and combined with CLS according to the selected head mode.

## 5. The two v3-legacy adapters

Both adapters use the same 'UnifiedDenseAdapter' class and the same bottleneck
width, but they have different modes and receive different normalized states.

| Branch | Input | Mode | Main purpose |
|---|---|---|---|
| Pre adapter | 'Norm1(x_l)' | 'conv_channel' | Modify token stream before MHSA using local 3D structure and channel gating. |
| Post adapter | 'Norm2(x'_l)' | 'conv_spatial' | Modify token stream after attention using local 3D structure and spatial gating. |

The canonical native-3DINO settings are:

~~~
conv_dim             = 16
dense_token_scope     = "all"
down_style            = "legacy_two_stage"
conv_style            = "single"
activation_style      = "legacy"
dropout_adapter       = 0.3
bus_tap               = "post_dropout"
patch_size            = (10, 10, 10)
channel reduction     = 2
spatial kernel        = 7
pre activation        = enabled
post activation       = disabled
~~~

### 5.1 Down projection

For each adapter, the input is a token sequence 'z' of shape '(B,N,D)'.

For concat DenseBus:

~~~
cat_l = concat[z_l, previous bus tensors]
down  = QuickGELU(Linear(D + W*d_p, 2*d_p)(cat_l))
r_l   = Linear(2*d_p, d_p)(down)
~~~

For weighted-sum or mean DenseBus, the current feature first uses only its
'D' channels:

~~~
down = QuickGELU(Linear(D, 2*d_p)(z_l))
r_l  = Linear(2*d_p, d_p)(down)
r_l  = r_l + dense_in_l                         # weighted/mean history
~~~

Here 'r_l' has shape '(B,N,d_p)'. The reduced representation is split into
CLS and patch parts:

~~~
cls    = r_l[:, :1].reshape(B, d_p, 1, 1, 1)
patch  = r_l[:, 1:].reshape(B, 10, 10, 10, d_p)
patch  = patch.permute(0, 4, 1, 2, 3)
~~~

The current implementation also applies the transformation function to the
CLS singleton volume. Thus, the CLS path is not silently bypassed when the
adapter is configured with channel or spatial attention.

### 5.2 3D convolution

For the canonical 'conv_style="single"', the reduced patch tensor passes a
single 'Conv3d(d_p,d_p,kernel_size=3,padding=1)'. The convolution operates on
the '10 x 10 x 10' patch lattice, not on the original '120 x 160 x 160'
voxels. It therefore mixes nearby MRI patches at the bottleneck dimension.

The up projection is:

~~~
u_l = Linear(d_p, D)(Dropout(a_raw_l, p=0.3))
~~~

Both 'up.weight' and 'up.bias' are initialized to zero. At initialization the
adapter residual entering the main Transformer stream is therefore exactly
zero, although the adapter's reduced output can still populate the DenseBus
and receive gradients. This gives a near-identity initial main path without
removing the adapter from the optimization graph.

The legacy implementation applies 'QuickGELU' before the selected
transformation when 'activation_style="legacy"' and 'use_pre_activation=True'.
For a 'conv_channel' or 'conv_spatial' mode it applies another 'QuickGELU'
after the convolution before the attention module. This is an exact source
behavior; a simplified diagram with only one activation is not equivalent.

### 5.3 Channel attention in the pre adapter

'ChannelAttention3D' receives 'X' with shape '(B,d_p,10,10,10)'. It computes
two global descriptors:

~~~
g_avg = AdaptiveAvgPool3d(X) -> (B,d_p,1,1,1)
g_max = AdaptiveMaxPool3d(X) -> (B,d_p,1,1,1)
~~~

Both descriptors pass through the same bottleneck MLP implemented by '1x1x1'
convolutions:

~~~
MLP(g) = Conv1x1(d_p -> d_p/2)
         -> QuickGELU
         -> Conv1x1(d_p/2 -> d_p)
~~~

The gate is:

~~~
c = sigmoid(MLP(g_avg) + MLP(g_max))
X_channel = X * c
~~~

The gate is constant over the spatial lattice for each sample and channel. It
answers “which reduced feature channels are useful for this volume?”, not
“which spatial locations are useful?”. The pre adapter uses this channel mode
after its convolution.

### 5.4 Spatial attention in the post adapter

'SpatialAttention3D' receives the reduced tensor 'X' with shape
'(B,d_p,10,10,10)'. It compresses the channel axis in two ways:

~~~
s_avg = mean(X, dim=channel) -> (B,1,10,10,10)
s_max = max(X, dim=channel)  -> (B,1,10,10,10)
s     = concat[s_avg, s_max]  -> (B,2,10,10,10)
~~~

Then:

~~~
a = sigmoid(Conv3d(2 -> 1, kernel=7, padding=3)(s))
X_spatial = X * a
~~~

The gate varies over the 3D patch grid and is shared across the reduced
channels at each location. It answers “where in the volume should the adapter
emphasize or suppress the bottleneck representation?”. The post adapter uses
this spatial mode after its convolution.

Channel attention and spatial attention are therefore complementary, not two
names for the same operation:

~~~
pre:  token -> down -> 3D conv -> QuickGELU -> channel gate -> dropout -> up
post: token -> down -> 3D conv -> QuickGELU -> spatial gate -> dropout -> up
~~~

## 6. DenseBus: causal cross-layer adapter memory

### 6.1 What is carried

At each layer, the adapter produces a reduced tensor 'a_l' with shape
'(B,N,d_p)'. Because 'bus_tap="post_dropout"', the current bus is the
dropout output, not the pre-dropout tensor. With 'dense_token_scope="all"', it
contains both CLS and all patch tokens.

There are two separate histories:

~~~
history_pre  = [a_pre,0, a_pre,1, ...]
history_post = [a_post,0, a_post,1, ...]
~~~

The pre adapter never consumes post buses, and the post adapter never consumes
pre buses in this v3-legacy path. There is no direct pre/post bus fusion.

DenseBus is causal: layer 'l' can consume buses from earlier layers only. It is
not a strict recurrent hidden state because there is no single hidden state
updated by a recurrent cell; it is a list of previous adapter outputs with a
chosen mixing rule.

### 6.2 Concat mode

For a window 'W', the last 'W' previous buses are selected. If fewer than 'W'
exist, zero tensors are prepended. The adapter input becomes:

~~~
cat_l = [z_l; a_{l-W}; ...; a_{l-1}]
~~~

The resulting input dimension is 'D + W*d_p'. Concat preserves the individual
identity of every bus in separate channel groups, but increases the down
projection size and parameter count.

### 6.3 Mean mode

The earlier buses are averaged elementwise at bottleneck dimension:

~~~
dense_in_l = (1/l) * sum_{j=0}^{l-1} a_j
r_l = r_l + dense_in_l
~~~

This uses no learned mixing scalars and loses the identity of individual
layers.

### 6.4 Weighted-sum mode

For the standard weighted mode, each layer has a row of learned logits in
'pre_dense_W' or 'post_dense_W'. For 'l > 0':

~~~
alpha_l = softmax(W[l, 0:l])
dense_in_l = sum_j alpha_l[j] * a_j
r_l = r_l + dense_in_l
~~~

The pre and post matrices are distinct. They are initialized to zero in
'legacy_uniform', so the initial softmax is uniform over the available causal
history. Training can learn recency or long-range preferences. The optional
'self_recency_softmax' schedule adds a learned self weight and a recency prior;
that is not the ordinary historical W24 weighted configuration and must be
recorded as a separate variant.

The current native-3DINO decision-4 / DA-VPT reference uses full-history W24
weighted sum. The measured decision-4 result preferred W24 weighted plus focal
for Accuracy/resource efficiency, but it remains one-seed exploratory
evidence, not proof that weighted sum dominates concat across seeds.

### 6.5 Why DenseBus is not “just skip connections”

There are two paths from an adapter:

1. 'up(a_l)' is an immediate residual bypass into the main token stream;
2. 'a_l' is a reduced representation stored for later adapters.

Thus an adapter can influence its own block through 'u_l' and later blocks
through the corresponding bus. The bus operates in a low-dimensional learned
feature space ('d_p=16'), while the residual bypass returns to the backbone
space ('D=1024').

## 7. Raw deep DA-VPT-inspired prompts

### 7.1 Prompt parameters

'RawDeepPrompts' stores an independent parameter bank for every Transformer
block:

~~~
P_raw: (L, M, D) = (24, 5, 1024) in the standard native-3DINO run
~~~

The bank is initialized with truncated normal noise. At block 'l', the slice
'P_raw[l]' is expanded across the batch; it is not generated from the current
patient image.

### 7.2 Prompt insertion

For a raw-prompt block:

~~~
p_l       = P_raw[l].expand(B, M, D)
p_norm_l  = Norm1_l(p_l)
u_l       = Norm1_l(x_l)
joint_l   = concat[p_norm_l, u_l]                 # (B, M+N, D)
out_l     = MHSA_l(joint_l)
prompt_o  = out_l[:, :M]
image_o   = out_l[:, M:]
~~~

Only 'image_o' continues in the standard path. 'prompt_o' is discarded after
the block and is not fed as the prompt of the next block. This is VPT-Deep
behavior: each block owns its prompt bank. The final prompt output may be
optionally sent to the head only when 'last_prompt_to_head' is enabled.

Because all 'M+N' tokens enter the same MHSA, the raw prompts can attend to
each other and to image tokens, and image tokens can attend to raw prompts.
This is joint self-attention; it is not the prompt-wise cross-attention used by
the separate EViKO-v4 context generator design.

### 7.3 DA-VPT metric features

The metric branch uses the normalized raw prompt before MHSA as a proxy query:

~~~
qkv = block.attn.qkv(p_norm_l)
proxy_q = qkv[..., :D]                             # Q projection
~~~

The image-token attention output is the sample feature source. In the current
native-3DINO W24 implementation, 'ml_pool="mean"' means:

~~~
cls_sample   = image_o[:, 0, :]                    # (B,D)
patch_sample = mean(image_o[:, 1:, :], dim=1)      # (B,D)
~~~

The metric loss is computed only on the configured active layers, typically
the last 'ml_last_n' blocks. The current B2-style reference uses 'ml_last_n=1'.

### 7.4 Proxy-anchor-like objective in code

All proxies and samples are L2-normalized. For proxy 'm' and sample 'i':

~~~
s[m,i] = cosine(proxy_m, sample_i)
positive[m,i] = prompt_class_mask[m, label_i]
negative[m,i] = 1 - positive[m,i]
~~~

With margin 'mu=0.1' and scale 'alpha=32':

~~~
pos_term[m] = log(1 + sum_i positive[m,i] * exp(-alpha*(s[m,i]-mu)))
neg_term[m] = log(1 + sum_i negative[m,i] * exp( alpha*(s[m,i]+mu)))
~~~

The implementation averages 'pos_term' only over proxies that have at least
one positive sample, then adds the mean negative term over all proxies. A proxy
with no positive sample in a physical batch can therefore still receive a
negative push-away contribution. This is important for KL4 because it is rare
in the B8 train batches.

The model computes:

~~~
L_patch_raw = average active-layer proxy loss on patch_mean samples
L_cls_raw   = average active-layer proxy loss on CLS samples
L_ML        = beta * L_patch_raw + lambda * L_cls_raw
~~~

The training engine uses:

~~~
L_total = L_task + L_ML + L_ViaPT_KL
~~~

For ordinary raw DA-VPT, 'L_ViaPT_KL=0'. The task loss is normally focal loss
with gamma '1.2' under the current R1 protocol.

### 7.5 Prompt-to-class mapping

The initial mapping is deterministic. For the standard case 'M=C=5', each
prompt is assigned to one KL class. The runner skips the semantic pre-pass when
'guided_prompts == num_classes', because the identity mapping is already the
exact fixed solution in this configuration.

When the number of guided prompts is smaller than the number of classes, the
model can accumulate class-wise final CLS representations and refresh the
mapping using normalized class means plus a cosine-similarity k-means-like
assignment. That branch is a clustering/compression of class semantics; it is
not active semantic discovery in the standard M=C=5 run.

### 7.6 Task-gradient routing

With 'task_grad_to_prompt="on"', the focal/task loss and metric loss both use
their ordinary graph. With it off, 'code/baselines/common/engine.py' performs
gradient surgery:

1. backward the task loss;
2. measure and clear only the raw-prompt gradients;
3. backward the metric and ViaPT auxiliary terms;
4. keep metric gradients to adapters unless the graph does not connect them.

This switch changes gradient routing, not the forward architecture. The
engine logs task-to-prompt, ML-to-prompt and ML-to-adapter gradient norms on
the first batch of each epoch; those diagnostics should be retained for any
interpretation of DA-VPT results.

## 8. Trainable parameter inventory

For the canonical native-3DINO v3-legacy weighted W24 run with raw prompts
disabled:

| Component | Frozen/trainable | Shape or count |
|---|---|---|
| Native 3DINO patch embed, tokens, 24 blocks, final norm | frozen | approximately 309M total backbone parameters; exact count comes from the loaded checkpoint |
| Pre adapters | trainable | 24 copies of 'UnifiedDenseAdapter(conv_channel)' |
| Post adapters | trainable | 24 copies of 'UnifiedDenseAdapter(conv_spatial)' |
| 'pre_dense_W', 'post_dense_W' | trainable in weighted mode | '(24,24)' each; only causal prefixes are used |
| Raw deep prompts | trainable only when 'prompt_mode=davpt' | '(24,M,1024)' |
| Classifier head | trainable | 'Linear(1024,5)' for CLS mode |

The decision-4 weighted W24 adapter control measured approximately 2.80M
trainable parameters. A prompt-enabled run adds 'L*M*D' raw prompt parameters
and any prompt-head parameters required by its head mode. The authoritative
count for a specific run must be taken from its 'meta.json' and
'count_trainable_params', not copied from another variant.

The optimizer is built over parameters with 'requires_grad=True'. A checkpoint
that claims to be PEFT but contains trainable backbone weights, or whose
optimizer omits a declared trainable component, is invalid for this protocol.

## 9. Current R1 training and evaluation contract

All current scientific runs in this queue use the 'ijepa_r1' data pipeline.
The active values are:

| Item | Value |
|---|---|
| train batch | physical B8, no gradient accumulation |
| evaluation batch | B4 |
| precision | BF16 AMP |
| workers | train 8, validation/test 4; keep fixed within a seed group |
| seed | 42 by default; multi-seed groups explicitly list their seeds |
| horizon | 30 epochs |
| early stopping | patience 10, only after epoch 25 |
| optimizer | Adam, 'lr=1e-4', weight decay 0 |
| scheduler | OneCycleLR, max LR '3e-4', 'pct_start=.2', 'div_factor=10', 'final_div_factor=1000', cosine |
| clipping | gradient norm 1 |
| task | five KL classes, 0 through 4 |
| primary checkpoint rule | validation Accuracy; retain best-validation-QWK separately |
| test | evaluate after the validation rule is fixed; do not choose a final checkpoint by test metrics |

R1 is not merely a label. Its crop/flip transforms use worker-local random
state. The current code seeds workers and the DataLoader generator, but does
not checkpoint every worker RNG state. Changing 'num_workers' can change which
worker consumes which random stream, so it can change augmentations, training
trajectory and final metrics. Worker count is therefore part of the protocol,
not a free throughput knob, until a per-sample stateless RNG refactor has been
validated.

The final test report must retain, from the same selected checkpoint:

- Accuracy;
- QWK/Kappa;
- MAE and RMSE;
- within-one accuracy;
- macro OvR ROC-AUC and per-class AUC;
- macro/per-class F1;
- confusion matrix;
- calibration/ECE artifacts when supported;
- training and validation curves.

## 10. Checkpoint and evaluation semantics

The common runner stores at least 'best_acc.pt', 'best_kappa.pt', 'last.pt' and
the trainable-only artifact. The two best checkpoints can have different
parameters and therefore different test metrics. Metrics from one checkpoint
must never be combined with metrics from the other.

The old live-table exploratory rule sometimes selected whichever checkpoint
had higher test Accuracy. That is test-oracle selection and is not valid as a
final paper protocol. For a final claim:

~~~
validation determines the checkpoint
-> load that one checkpoint
-> evaluate the test split once
-> report all metrics from that same prediction vector
~~~

## 11. Relation to the separate EViKO-v4 context path

The adapter model above should not be described as having semantic base/delta
cross-attention. Those concepts belong to 'code/eviko_conv/' and to the
context-generator experiments.

The separate context-aware design uses a layer-specific semantic base prompt
'B_l' and a patient-conditioned correction. Its intended invariant is:

~~~
B_l is already in D-space and bypasses the correction up-projection
context -> candidate correction -> U_delta -> Delta_l
P_l = B_l + gated Delta_l
~~~

Prompt-wise cross-attention there creates one context vector for each base
prompt. It is not the same as raw DA-VPT's joint '(M+N)' self-attention.

The no-adapter generator branch in
'code/baselines/densetransformer_3dino/src/generator.py' is another separate
graph:

~~~
initial patch tokens E0
  -> ImageTokenSeed (shallow prompt seed)
base deep prompts B_l + instance prompts
  -> paired Lite-GRU residual update
  -> prompt tokens enter MHSA
layer 1 output
  -> train-only PCA(128) + learned tail for later instance prompts
~~~

The 'PairedLiteGRU' implementation enforces 'base.shape == instance.shape ==
(B,5,D)' and performs index-paired updates. Its update is a GRU-inspired
gated residual, not a recurrent GRU with hidden state passed from one
Transformer layer to the next. 'src/viapt_model.py' similarly combines three
image-conditioned slots with two static metric-guided slots for its C3
variant. Neither branch should be folded into the canonical v3 adapter
description.

## 12. Difference from the cited papers

### Native 3DINO versus ImageNet ViT

Native 3DINO is a native 3D pretrained ViT-L/24. It is not the ImageNet-21k
ViT-B inflated to 3D, and it is not the ImageNet ViT-L inflated to 3D. The
backbone size may be similar to ImageNet ViT-L, but the checkpoint lineage,
patch embedding and positional representation are different.

### Current raw DA-VPT versus DA-VPT paper

The current path is accurately called **DA-VPT-inspired metric-guided VPT on
the v3-legacy DenseTransformer**, not an exact reproduction. Important
differences include:

| Axis | DA-VPT paper | Current native-3DINO branch |
|---|---|---|
| physical batch | paper main settings use a larger batch, including B32 regimes | physical B8 |
| optimization horizon | paper settings are substantially longer | 30 epochs with current early-stop rule |
| task loss | CE-centered paper formulation | usually focal gamma 1.2 |
| trainable path | prompt/head-centered VPT variants | adapters, DenseBus weights, prompts and head can all train |
| prompt count | paper studies regimes where 'M' can be much smaller than classes and uses prompt designs beyond M=C | standard queue uses 'M=C=5' |
| metric samples | paper saliency/token construction is not identical to this implementation | mean over the 1000 post-MHSA patch tokens plus separate CLS |
| prompt output | discarded per deep block in both high-level designs | discarded per block; final head use is optional |
| DA-VPT+ details | selected K/V bias recipe exists in the paper family | not silently claimed or merged into this raw path |
| warm-up and tuning | paper-specific | project R1 protocol and current gate values |

The metric loss is conceptually related to Proxy-Anchor/smoothed-NCA guidance,
but the code-level batch composition and gradient routing govern the actual
experiment. In particular, 'ml_pool="mean"' gives one patient-level patch
representation rather than treating all 1000 patches as independent labelled
samples.

### Current adapter path versus EViKO-v4 papers/designs

The v3-legacy adapter path has no learned semantic base prompt, no generator
cross-attention, no persistent generator state and no prompt correction
'B+Delta' operation. Those are separate ablations. A result from one path
cannot be used as evidence about a component that is absent from its graph.

## 13. End-to-end pseudocode

~~~python
# image: [B, 1, 120, 160, 160]
x = backbone.patch_embed(image)                         # [B, 1000, 1024]
x = cat([backbone.cls_token.expand(B, 1, D), x], dim=1) # [B, 1001, 1024]
x = x + backbone.pos_embed

pre_history, post_history = [], []

for l, block in enumerate(backbone.blocks):
    u = block.norm1(x)

    dense_pre = mix(pre_history, l, pre_W)               # [B,1001,16] or None
    a_pre, up_pre = pre_adapter[l](u, pre_history,
                                   dense_in=dense_pre)
    pre_history.append(a_pre)

    if raw_prompts is None:
        attn = block.attn(u)
    else:
        p = block.norm1(raw_prompts.layer(l, B))
        joint = cat([p, u], dim=1)                       # [B,1001+M,1024]
        joint_out = block.attn(joint)
        prompt_out, attn = joint_out[:, :M], joint_out[:, M:]
        cache_metric_query_and_image_features_if_enabled(p, attn)

    attn = block.ls1(attn) if block.ls1 is not None else attn
    x = x + attn + up_pre

    v = block.norm2(x)
    dense_post = mix(post_history, l, post_W)
    a_post, up_post = post_adapter[l](v, post_history,
                                       dense_in=dense_post)
    post_history.append(a_post)

    mlp = block.mlp(v)
    mlp = block.ls2(mlp) if block.ls2 is not None else mlp
    x = x + mlp + up_post

x = backbone.norm(x)
logits = head(x[:, 0])

loss = task_loss(logits, labels) + metric_loss_if_enabled(labels)
~~~

## 14. Required diagnostics before trusting a run

Every new run should retain enough evidence to answer these questions:

1. Did the checkpoint loader detect the intended native architecture and load
   the declared pretrained weights without random fallback?
2. Are all native backbone parameters frozen and are all declared adapter,
   DenseBus, prompt and head parameters included in the optimizer?
3. Is the token geometry exactly '1000 + CLS', with patch grid '10^3'?
4. Are pre and post histories separate, causal and using the declared W24
   mixing rule?
5. Are adapter residual norms, bus norms and weighted DenseBus coefficients
   logged by layer?
6. For DA-VPT, are 'patch_raw', 'cls_raw', weighted terms and task/ML gradient
   norms logged, together with class coverage in each physical batch?
7. Is the same validation-selected checkpoint used for Accuracy, QWK, AUC, F1,
   MAE, confusion matrix and curves?
8. Are R1 data path, CSV hash, MRI root, pretrained hash, source hash,
   worker counts, GPU identity and concurrency recorded?

Useful source anchors:

- native loader and SDPA attention: 'code/eviko_conv/backbone.py';
- canonical model and block loop:
  'code/baselines/densetransformer_3dino/src/model.py';
- adapter, channel/spatial attention and metric loss:
  'code/baselines/densetransformer/src/model.py';
- task/ML gradient routing and checkpoint loop:
  'code/baselines/common/engine.py' and 'code/baselines/common/runner.py';
- native SSF/Convpass alternatives:
  'code/baselines/densetransformer_3dino/src/native_peft.py';
- image-token generator/Lite-GRU branch:
  'code/baselines/densetransformer_3dino/src/generator.py';
- ViaPT C3 branch:
  'code/baselines/densetransformer_3dino/src/viapt_model.py'.

## 15. Short interpretation

The current model is best understood as a frozen native 3D representation with
two low-dimensional, spatially structured residual adaptation streams:

~~~
pre/channel branch  -> changes what enters MHSA
post/spatial branch -> changes the post-attention state before the MLP update
DenseBus            -> lets each branch reuse earlier reduced features
raw DA-VPT          -> adds per-layer learned tokens that jointly attend with image tokens
head                -> maps the final frozen-normalized CLS representation to KL 0..4
~~~

The strongest architectural caveat is that several mechanisms can train at
once: adapters alter image features, DenseBus feeds adapter history forward,
raw prompts alter MHSA, and metric loss can backpropagate through both prompt
and feature paths. Therefore a higher or lower test score cannot be assigned
to “channel attention”, “spatial attention”, “DenseBus” or “DA-VPT” in
isolation unless the corresponding paired control and checkpoint protocol are
held fixed.


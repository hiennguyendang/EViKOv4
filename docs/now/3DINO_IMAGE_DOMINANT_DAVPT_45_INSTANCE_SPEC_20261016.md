# Image-dominant 3DINO + DA-VPT instance-prompt specification

> Status: agreed design specification and implementation contract. The current
> code path is in `code/baselines/densetransformer_3dino/` and the serial queue
> is `code/run_3dino_image_instance_ablation.sh`.
>
> Date: 2026-10-16.
>
> Scope: a project-specific hybrid that keeps five deep DA-VPT-style semantic
> prompts, generates forty-five image-conditioned instance prompts at block 0,
> restricts prompt-to-prompt MHSA interactions by class, and evaluates five
> class candidates with one shared scalar scorer.

This is not an exact reimplementation of DVPT, ViaPT, or the original DA-VPT
paper. It borrows selected ideas from those methods while preserving the
current EViKO/3DINO vocabulary and R1 protocol.

## 1. Design decision

The model uses a frozen native 3DINO ViT-L/24 backbone with D = 1024,
L = 24 Transformer blocks and N = 1000 image patch tokens. The trainable
prompt system is:

~~~text
five deep semantic base prompts per layer
        +
forty-five shallow image-conditioned instance prompts at block 0
        +
fixed class-group MHSA mask
        +
one shared five-way candidate scorer
~~~

The core design choices are:

1. The image must dominate instance-prompt construction. A base prompt gives
   only a weak semantic anchor; it must not fully determine the instance
   prompt.
2. The image-conditioned instance prompts are generated once, before block 0.
   There is no PCA, no generator at every layer, and no DVPT-style down/up
   update MLP in later blocks.
3. The forty-five instance prompts are allowed to learn through ordinary
   frozen-backbone MHSA and MLP computation. They are not repeatedly replaced
   by a generator.
4. A fixed mask prevents a prompt belonging to one KL class from directly
   mixing with prompts belonging to another class. Real image tokens can still
   communicate with every prompt group.
5. The final head is called five times, once for each class candidate, but the
   scorer is shared. This avoids five independent large classifier heads.

The intended interpretation is:

~~~text
B_l[c] = class-semantic anchor at layer l
I_0[c,r] = image-dominant, class-anchored instance prompt
~~~

where c is in {0,1,2,3,4} and r is in {1,...,9}.

## 2. Backbone and token geometry

The backbone remains native 3DINO ViT-L/24:

| Quantity | Value |
|---|---:|
| Transformer depth | 24 |
| Hidden dimension D | 1024 |
| Attention heads | 16 |
| MLP dimension | 4096 |
| Patch tokens | 1000 |
| CLS tokens | 1 |
| Deep base prompts | 5 per layer |
| Instance prompts | 45 at block 0 |
| Block-0 sequence length | 1051 |

The block-0 token order is fixed as follows:

~~~text
[ B_0[0], ..., B_0[4],
  I_0[0,1], ..., I_0[0,9],
  I_0[1,1], ..., I_0[1,9],
  ...,
  I_0[4,1], ..., I_0[4,9],
  CLS, patch_1, ..., patch_1000 ]
~~~

The five deep base prompts for later blocks are still present in the normal
deep-prompt insertion location. The forty-five instance prompts are inserted
only at block 0 and remain in the token stream through later blocks. They are
not regenerated or removed after block 0.

The exact existing external-Norm1/insertion convention must be preserved for
the base prompts. The implementation must not silently move the prompts across
the normalization boundary while adding the new instance branch.

## 3. Generator: image-dominant construction

### 3.1 Input

The generator receives the block-0 image tokens before prompt concatenation:

~~~text
T_0: [B, 1000, 1024]
~~~

The generator uses image tokens only for its visual context. The base prompt is
not passed through the generator's convolutional trunk and is not sent through
the generator up-projection.

### 3.2 Image summarization trunk

The proposed lightweight image trunk is:

~~~text
T_0                         [B, 1000, 1024]
  -> reshape                 [B, 1024, 10, 10, 10]
  -> depthwise Conv3D        [B, 1024, 10, 10, 10]
  -> GELU
  -> pointwise Conv3D        1024 -> 128 channels
  -> GELU
  -> global spatial mean     h_img: [B, 128]
~~~

The depthwise convolution is a local 3D mixing step. The pointwise convolution
compresses the image context to a small generator latent. Global spatial mean
is used only to produce a compact generator context; the original patch tokens
remain in the Transformer and are not replaced by this pooled vector.

### 3.3 Nine shared slot embeddings

Use nine learnable slot embeddings shared across the five classes:

~~~text
E_slot[r]: [128], r = 1,...,9
z_r = h_img + E_slot[r]
~~~

The slots are not class-specific parameter copies. Class identity is supplied
by the semantic base prompt in the following mixing step. This keeps the
generator small and makes the nine slots represent different instance/context
roles instead of duplicating five independent generator banks.

Each slot is projected into the backbone embedding space with one shared
projection:

~~~text
h_img_r = W_up(z_r)
W_up: 128 -> 1024
h_img_r: [B, 1024]
~~~

The same h_img_r is used to construct the corresponding slot for all five
class candidates. This is intentional: the image branch carries patient
information, while the base prompt selects the class-conditioned semantic
anchor.

### 3.4 Image-dominant base/instance mixing

Let B_0[c] be the learned block-0 base prompt for class c. Normalize the two
branches before mixing:

~~~text
h_img_r_norm = Normalize(h_img_r)
b_c_norm     = Normalize(B_0[c])
~~~

Use a two-way softmax gate:

~~~text
[g_img, g_base] = softmax([a_img, a_base])
~~~

Initialize the logits so that:

~~~text
g_img  = 0.80
g_base = 0.20
~~~

The gate is a small trainable global control, initialized to favor image
information. The initial instance prompt is:

~~~text
I_0[c,r] = LayerNorm(g_img * h_img_r_norm + g_base * b_c_norm)
~~~

Thus the initial instance prompt is class-conditioned but image-dominant. It is
not a copy of the base prompt, and it is not a purely class-agnostic image
token. During training, the gate may adapt, but its value must be logged. A
gate that saturates near g_base = 1 would indicate that the intended
image-dominant design has collapsed.

The same h_img_r is combined with each b_c, producing:

~~~text
I_0[0,1..9], I_0[1,1..9], ..., I_0[4,1..9]
~~~

All forty-five prompts are generated for every input, including at inference
time. The ground-truth label is never used to choose which class group to
generate.

### 3.5 Parameter estimate

For D=1024 and generator latent width 128, the approximate additional
trainable parameters are:

| Component | Approximate parameters |
|---|---:|
| Depthwise 3x3x3 Conv3D | 27,648 |
| Pointwise 1024 -> 128 Conv3D | 131,072 |
| Shared 128 -> 1024 projection | 132,096 |
| Nine 128-dimensional slot embeddings | 1,152 |
| Two scalar gate logits | 2 |
| **Generator subtotal** | **292k** |

The exact count depends on whether the implementation includes biases and
normalization affine parameters. It must be measured from the instantiated
model and written to meta.json; the table is only a planning estimate.

The five deep prompts add:

~~~text
24 * 5 * 1024 = 122,880 parameters
~~~

The shared scalar candidate scorer described below has approximately 3,073
parameters. No new Q/K/V matrices are introduced.

## 4. What happens after block 0

The instance prompts are ordinary tokens after their construction. They enter
the frozen Transformer block and are updated by the normal residual MHSA and
MLP operations:

~~~text
I_0[c,r]
  -> masked MHSA
  -> residual addition
  -> MLP
  -> residual addition
  -> I_1[c,r]
  -> ...
  -> I_24[c,r]
~~~

There is no separate instance-prompt update network. In particular, this
design does not do any of the following:

- no per-layer image-to-prompt generator;
- no PCA compression or PCA-based random completion;
- no repeated down -> up update of all forty-five prompts;
- no learned instance Q/K/V projection matrices;
- no explicit residual I_l + Delta_l generated outside MHSA;
- no replacement of the instance tokens after block 0.

The normal frozen attention projections still transform every token into Q, K
and V. "No new Q/K/V parameters" means that the existing 3DINO attention
weights are reused; it does not mean that the attention computation lacks Q,
K or V tensors.

## 5. Fixed MHSA masking

### 5.1 Purpose

The five base prompts encode distinct semantic class candidates. If all fifty
prompts were allowed to attend to one another without restrictions, a prompt
for one class could directly absorb the representation of another class. This
could destroy the separation learned by the DA-VPT metric objective.

The mask therefore restricts prompt-to-prompt edges by class while retaining
normal image-token communication.

### 5.2 Allowed edges

Define the five prompt groups:

~~~text
G_c = { B_0[c], I_0[c,1], ..., I_0[c,9] }
~~~

For a prompt query in G_c, allow keys from:

~~~text
all real tokens (CLS and all patch tokens)
G_c itself
~~~

For a real-token query (CLS or a patch token), allow keys from:

~~~text
all real tokens
all five prompt groups
~~~

Block every prompt-query edge from G_c to G_d when c != d.

In matrix form, the prompt-to-prompt part is block diagonal:

~~~text
             key prompt groups
             G0       G1       G2       G3       G4
query G0     allow    block    block    block    block
      G1     block    allow    block    block    block
      G2     block    block    allow    block    block
      G3     block    block    block    allow    block
      G4     block    block    block    block    allow
~~~

The real-token rows are not block diagonal. This is important: the CLS and
patch tokens can receive information from every class candidate, allowing the
backbone representation to compare the candidates before the final head.

### 5.3 Fixed and label-independent

The mask is determined only by token positions. It must be identical for every
sample and must not use the ground-truth KL label. It is therefore a structural
attention prior, not label leakage.

The same class-group mapping must be used at training and inference. The
implementation should build the index map once from the declared token order,
then assert that the mask has the expected shape and blocked cross-class edges.

### 5.4 Parameter and runtime effects

The mask has zero trainable parameters. It can still affect runtime:

- sequence length grows from 1001 to 1051;
- dense attention work grows by roughly (1051/1001)^2 - 1, about 10.2%,
  before backend-specific effects;
- an arbitrary attention mask may prevent the fastest fused SDPA/Flash backend;
- the implementation therefore uses structured SDPA calls for the masked path:
  one call for real-token queries and one call per class prompt group;
- the implementation must continue to use SDPA and must measure peak VRAM;
- never materialize an unnecessary full (B, heads, 1051, 1051) attention
  probability tensor.

The exact SDPA mask polarity must be verified in the actual PyTorch call. Some
APIs interpret boolean True as "allowed", while other attention APIs interpret
boolean True as "blocked". A unit test must catch an inverted mask before any
training run.

## 6. Final head: five candidate evaluations, one shared scorer

After the final Transformer block and final normalization, split the prompt
tokens into their class groups. For each class c, compute:

~~~text
b_c_final = final output of B[c]
h_c_final = mean(final outputs of I[c,1], ..., I[c,9])
z_final   = final CLS output
u_c       = concat(z_final, b_c_final, h_c_final)
~~~

The shape is:

~~~text
z_final:   [B, 1024]
b_c_final: [B, 1024]
h_c_final: [B, 1024]
u_c:       [B, 3072]
~~~

Apply the same scalar scorer five times:

~~~text
logit_c = SharedLinear(3072 -> 1)(u_c)
~~~

The output is:

~~~text
logits = [logit_0, logit_1, logit_2, logit_3, logit_4]
~~~

This is not five independent heads. It is one shared function evaluated on
five class-conditioned candidates. The class distinction comes from the
class-specific base prompt and the corresponding masked instance group. The
shared scorer has approximately:

~~~text
3072 weights + 1 bias = 3073 parameters
~~~

The nine instance prompts are mean-pooled only within their own class group.
They are not mean-pooled across all forty-five prompts. Cross-class pooling
would reintroduce the semantic dilution that this mask is intended to avoid.

The head deliberately includes b_c_final even though the instance branch is
image-dominant. The base branch carries the stable class semantics; the
instance branch carries patient-specific evidence. The head sees both signals
separately, so the instance representation cannot erase the base semantics by
being added into one undifferentiated vector.

## 7. Loss and gradient routing

The task loss remains the declared R1 task objective. The five logits are
passed to the existing focal/CE/ordinal-CE selection used by the chosen run;
this document does not silently change the loss.

The default metric-guidance rule is:

~~~text
DA-VPT metric loss -> five final base prompts only
task loss          -> shared head, base prompts, instance prompts,
                      masked MHSA, and block-0 generator
~~~

The forty-five instance prompts are not used as fixed class proxies in the
main experiment. Treating their per-sample values as metric proxies would mix
patient-specific variation into the class reference geometry and would make
the metric objective hard to interpret.

For the main run, log separately:

- task-loss gradient norm through the generator;
- metric-loss gradient norm through the base prompts;
- total gradient norm for generator, base prompts and head;
- whether the instance branch receives metric-loss gradients accidentally.

An optional ablation may route metric loss through instance prompts, but it
must be a separately named run and must not be merged with the main result.

## 8. Required diagnostics

Every run using this design must save the following diagnostics in addition to
the normal R1 artifacts:

1. g_img and g_base over training, including min/mean/max.
2. Norms of h_img_r, b_c, and I_0[c,r].
3. Cosine similarity between each instance prompt and its base prompt.
4. Within-class slot diversity across the nine slots.
5. Cross-class prompt similarity before and after MHSA.
6. Prompt-to-real-token and prompt-to-prompt attention mass, aggregated by
   class and by layer.
7. Generator, base-prompt and head gradient norms.
8. Final b_c_final, h_c_final and CLS contribution norms to the scorer.
9. Trainable parameter count, total parameter count, peak VRAM and sequence
   length.
10. A static-base versus image-conditioned-instance prediction comparison if
    the existing evaluation tooling can produce it without changing the
    protocol.

The diagnostics are needed to distinguish a genuine image-conditioned branch
from a collapsed branch that merely copies the semantic base prompt.

## 9. R1 protocol constraints

The experiment inherits the current R1 protocol. Unless a run manifest
explicitly declares a controlled change, keep:

- physical train batch size 8, without gradient accumulation;
- evaluation batch size 4;
- BF16 AMP;
- server-admitted workers; for this current 20GB migration campaign, use train
  workers 4 and evaluation/test workers 2, as recorded in the 20GB status doc;
- seed 42 by default;
- 30 epochs with patience 10;
- Adam, learning rate 1e-4, weight decay 0;
- OneCycleLR with max LR 3e-4, pct_start=0.2,
  div_factor=10, final_div_factor=1000, cosine schedule;
- gradient clipping at 1;
- the declared focal gamma and validation-based checkpoint selection;
- SDPA attention for native 3DINO;
- validation selection followed by one test evaluation.

The run must still produce the established metrics and artifacts: Accuracy,
QWK, MAE, F1, AUC, confusion matrix, training/validation curves, command and
configuration capture, source/data/pretrained hashes, checkpoint provenance,
and reproducibility metadata. Do not select an architecture or checkpoint
from test metrics for a final claim.

The generator and mask are architectural additions, not permission to change
data splits, augmentations, worker policy, batch semantics, loss selection or
checkpoint selection.

The historical protocol document records workers 8/4 for the larger quota. The
present 20GB campaign keeps the scientific batch/optimization protocol but
uses the already-admitted 4/2 worker setting. Do not silently raise workers on
the server; re-run the resource preflight first if its CPU quota differs.

## 10. Implementation acceptance tests

Before an expensive training run, the implementation must pass these checks.

### Shape and construction checks

- generator input is [B, 1000, 1024];
- reshape to [B, 1024, 10, 10, 10] is asserted;
- generator emits nine [B, 1024] image-slot vectors;
- final instance tensor is [B, 45, 1024];
- block-0 sequence is [B, 1051, 1024];
- final class tensors are [B, 5, 1024] for base and [B, 5, 9, 1024]
  for instance prompts;
- logits are [B, 5].

### Mask checks

- all same-class prompt edges are allowed;
- all cross-class prompt-query edges are blocked;
- every prompt can attend to CLS and all patch tokens;
- CLS and patch queries can attend to every prompt group;
- the mask is unchanged when the input label is changed;
- mask polarity is tested against a tiny attention example;
- masked attention does not produce NaNs.

### Gradient checks

- the frozen 3DINO backbone has no optimizer parameters and no unintended
  gradients are retained for update;
- generator, slot embeddings, base prompts and shared head receive task-loss
  gradients;
- the default metric loss reaches base prompts but not instance prompts;
- the image branch has a nonzero gradient on a synthetic batch;
- changing image tokens changes instance prompts while holding base prompts
  fixed;
- changing base prompt B_0[c] changes only the intended class-conditioned
  construction, not the image trunk output.

### Smoke and memory checks

- one forward/backward pass completes at the declared R1 batch size;
- SDPA remains active;
- peak VRAM is recorded;
- one short deterministic smoke replay records logits, loss and gradient
  summaries;
- the command, config and implementation hash are captured before training.

## 11. Risks and controlled follow-ups

The main risks are:

- the 45-token extension may disable a fused SDPA backend and consume more
  memory than the approximately 10% sequence-length estimate suggests;
- the shared image vector plus slot embeddings may produce insufficient slot
  diversity;
- the 0.80/0.20 gate may collapse toward the base branch;
- the class mask may make the five groups too isolated, reducing useful
  cross-class comparison;
- mean pooling nine instance tokens may still dilute slot-specific evidence;
- the shared scalar scorer may underuse the CLS representation or one of the
  two prompt branches;
- the generator may learn a shortcut that encodes class information through
  the base prompt rather than extracting image evidence.

Use separate ablations, in this order, if the main design is unstable:

1. unmasked prompt control;
2. fixed g_img=0.80, g_base=0.20 control;
3. learned gate versus fixed gate;
4. nine-slot attention pooling instead of mean pooling within each class;
5. base-only versus instance-only versus [CLS, base, instance] head inputs.

Do not add per-layer generators, PCA, DVPT update MLPs or new Q/K/V matrices
until this block-0 image-dominant design has been measured. Those changes would
confound the question of whether the shallow instance branch itself is useful.

## 12. Naming and reporting

Use a run name that records the actual design, for example:

~~~text
3dino_image_dominant_45inst_masked_sharedhead_r1_seed42
~~~

The report must state explicitly:

- native 3DINO ViT-L/24 is frozen;
- five deep base prompts are retained;
- forty-five instance prompts are generated once at block 0;
- the instance prompts are image-dominant with initial gate 0.80/0.20;
- the prompt mask blocks cross-class prompt-query edges;
- real-token rows can attend to all prompt groups;
- the same scalar head is evaluated five times;
- the 45 instance prompts are not used as DA-VPT metric proxies in the main
  run;
- this is a project hybrid, not an exact DVPT, ViaPT or DA-VPT reproduction.

## 13. Short algorithm

~~~text
Input MRI
  -> frozen native 3DINO patch embedding
  -> T0 = 1000 image tokens
  -> image generator: depthwise Conv3D -> pointwise Conv3D -> mean
  -> nine image slot vectors
  -> combine every slot with each of five base prompts using 0.80/0.20 gate
  -> 45 instance prompts
  -> concatenate 5 base + 45 instance + CLS + image tokens
  -> block-0 masked MHSA, blocking cross-class prompt edges
  -> ordinary frozen Transformer blocks; instance prompts persist
  -> final normalization
  -> for each class c: [CLS, base_c, mean(instance_c,1..9)]
  -> one shared scalar scorer evaluated for c=0..4
  -> five logits
  -> existing R1 task and metric objectives
~~~

## 14. Confirmed nine-run ablation queue

This section records the run list confirmed on 2026-10-16. Every run uses
seed 42 and mode R1. The queue contains nine runs, not ten: the no-adapter,
zero-instance, no-head, no-masking combination is intentionally omitted because
it duplicates the ordinary DA-VPT-style control already represented elsewhere.

### 14.1 Exact run matrix

| # | Run | Adapter / bus | Prompt system | MHSA mask | Head |
|---:|---|---|---|---|---|
| 1 | 3DINO DenseBus concat + hybrid vanilla DVPT | Both existing adapters, DenseBus concat | Original vanilla DVPT code | Original vanilla DVPT behavior | Original vanilla DVPT behavior |
| 2 | 3DINO DenseBus weighted-sum + hybrid vanilla DVPT | Both existing adapters, DenseBus weighted-sum | Original vanilla DVPT code | Original vanilla DVPT behavior | Original vanilla DVPT behavior |
| 3 | 3DINO no-adapter DA-VPT B2 + 45 instance | No adapters, no DenseBus | Five B2 base prompts + current 45-instance generator | Enabled | New shared candidate head |
| 4 | 3DINO no-adapter no-masking DA-VPT B2 + 45 instance | No adapters, no DenseBus | Five B2 base prompts + current 45-instance generator | Disabled | New shared candidate head |
| 5 | 3DINO no-adapter no-head DA-VPT B2 + 45 instance | No adapters, no DenseBus | Five B2 base prompts + current 45-instance generator | Enabled | Original CLS-only head |
| 6 | 3DINO no-adapter no-masking no-head DA-VPT B2 + 45 instance | No adapters, no DenseBus | Five B2 base prompts + current 45-instance generator | Disabled | Original CLS-only head |
| 7 | 3DINO no-adapter DA-VPT B2 + 0 instance | No adapters, no DenseBus | Five B2 base prompts; generator bypassed | Enabled | Reduced shared candidate head |
| 8 | 3DINO no-adapter no-masking DA-VPT B2 + 0 instance | No adapters, no DenseBus | Five B2 base prompts; generator bypassed | Disabled | Reduced shared candidate head |
| 9 | 3DINO no-adapter no-head DA-VPT B2 + 0 instance | No adapters, no DenseBus | Five B2 base prompts; generator bypassed | Enabled | Original CLS-only head |

Suggested artifact names are:

~~~text
3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed42
3dino_densebus_weightedsum_hybrid_dvpt_vanilla_r1_seed42
3dino_no_adapter_davpt_b2_45inst_masked_sharedhead_r1_seed42
3dino_no_adapter_davpt_b2_45inst_nomask_sharedhead_r1_seed42
3dino_no_adapter_davpt_b2_45inst_masked_nohead_r1_seed42
3dino_no_adapter_davpt_b2_45inst_nomask_nohead_r1_seed42
3dino_no_adapter_davpt_b2_0inst_masked_reducedhead_r1_seed42
3dino_no_adapter_davpt_b2_0inst_nomask_reducedhead_r1_seed42
3dino_no_adapter_davpt_b2_0inst_masked_nohead_r1_seed42
~~~

### 14.2 Family A: adapter plus original vanilla DVPT

Runs 1 and 2 keep both existing adapter branches and change only the DenseBus
mixing rule:

- run 1 uses DenseBus concat;
- run 2 uses DenseBus weighted-sum;
- the original vanilla DVPT implementation is used exactly as it exists in
  the repository;
- these runs do not add DA-VPT base prompts;
- these runs do not use the new five-class, forty-five-instance generator;
- these runs do not use the new class-group mask or the new shared candidate
  head;
- prompt count, prompt construction, attention behavior and head behavior
  remain those of the existing vanilla DVPT code.

The word hybrid means that the existing DenseBus adapter pipeline is combined
with vanilla DVPT. It does not mean a combination of vanilla DVPT with
DA-VPT.

### 14.3 Family B: no-adapter, B2 base prompts, forty-five instances

Runs 3 through 6 remove both trainable v3 adapter branches and therefore also
remove the DenseBus path. The frozen native 3DINO backbone remains unchanged.

They retain the exact B2 DA-VPT configuration currently selected for this
branch, including its existing prompt count and metric-loss settings. They
then use the generator defined in this document:

- five deep DA-VPT base prompts;
- nine shared image slots per class;
- 45 instance prompts total;
- initial gate 0.80 image / 0.20 base;
- generation once before block 0;
- no PCA, no per-layer generator and no new Q/K/V parameters;
- instance prompts persist through the Transformer.

Runs 3 through 6 are the 2 x 2 mask/head ablation:

| Variant | Mask | Head |
|---|---|---|
| Run 3 | Class-group mask | [CLS, base_c, mean(instance_c, 1..9)] through one shared scalar scorer |
| Run 4 | No prompt-group mask | Same new shared candidate head |
| Run 5 | Class-group mask | Original CLS-only head |
| Run 6 | No prompt-group mask | Original CLS-only head |

No-masking removes only the class-group restriction. It does not remove the
prompts, generator, MHSA or ordinary image-token attention.

No-head means that the 45 prompts still enter and persist through MHSA, but the
final classifier ignores them and uses the existing CLS-only Linear(1024, 5)
head.

### 14.4 Family C: no-adapter, B2 base prompts, zero instances

Runs 7 through 9 are controls for the contribution of the generator and the
45 instance prompts. They retain frozen native 3DINO, no adapters, no
DenseBus, five deep DA-VPT B2 base prompts and the existing B2 metric-loss
configuration.

They bypass the generator entirely. Zero instance means that no image slot,
slot embedding, instance prompt or instance-token mask block is created; it
does not mean that the five DA-VPT base prompts are removed.

For the runs with the reduced shared candidate head:

~~~text
z_final   = final CLS output
b_c_final = final base prompt for class c
u_c       = concat(z_final, b_c_final)       # 2048 dimensions
logit_c   = SharedLinear(2048 -> 1)(u_c)
~~~

The same reduced scorer is evaluated five times. For the no-head run, the
original CLS-only head is used.

With zero instances, the enabled mask blocks direct cross-class attention
between the five base prompts. The no-masking variant allows the five base
prompts to attend to one another normally while leaving real-token attention
unchanged.

The omitted tenth combination is:

~~~text
no adapter + B2 + 0 instance + no masking + no head
~~~

It is excluded because it is considered redundant with the ordinary DA-VPT
control. It must not be launched unless the existing ordinary-control
artifact is later found to be missing or architecturally different.

### 14.5 Intended comparisons

1. Runs 1 versus 2: DenseBus concat versus weighted-sum under original
   vanilla DVPT.
2. Runs 3 versus 4: effect of the class-group mask with the new 45-instance
   branch and new head.
3. Runs 5 versus 6: effect of the same mask when the 45-instance branch is
   present but ignored by the final head.
4. Run 3 versus run 5: whether the new candidate head exploits the
   image-conditioned instance prompts.
5. Run 4 versus run 6: the same head comparison without the mask.
6. Runs 7 through 9: whether the generator and 45 instance prompts add value
   beyond five B2 base prompts, and whether the reduced candidate head is
   useful without instance prompts.

Runs 1 and 2 are a separate adapter-plus-vanilla-DVPT family. They are not a
perfectly isolated comparison with runs 3 through 9 because they use the
existing vanilla DVPT architecture rather than the new image-dominant
generator.

### 14.6 Shared protocol and reporting

All nine runs inherit the R1 requirements in this document:

- seed 42 and mode R1;
- declared train/evaluation batch sizes, AMP, workers and scheduler;
- validation-based checkpoint selection;
- one test evaluation after checkpoint selection;
- Accuracy, QWK, MAE, F1, AUC and confusion matrix;
- training and validation curves;
- command, configuration, source, data and pretrained-checkpoint hashes;
- trainable parameter count, peak VRAM and runtime;
- metadata recording whether adapters, DenseBus, generator, mask and candidate
  head were enabled.

The no-adapter runs must not instantiate adapter parameters or DenseBus state.
The 45-instance runs must not use the ground-truth label to select a class
group. The vanilla DVPT runs must be checked against the existing code path
before launch so they are not silently replaced by the new generator design.



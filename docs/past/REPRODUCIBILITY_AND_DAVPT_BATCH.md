# Reproducibility audit and memory-efficient DA-VPT metric learning

Updated: 2026-07-27. This document is the current source of truth for two separate
questions: computational/statistical reproducibility, and the effective sample set of
DA-VPT's metric loss under 3D-MRI memory constraints.

## 1. What “reproducible” must mean here

There are two requirements and they must not be conflated.

1. **Computational repeatability:** same source, data, environment, command and seed should
   reproduce the same sampler order, augmented tensors and optimization trajectory. Exact
   equality is the debugging target; a final Accuracy alone is not sufficient evidence.
2. **Statistical reproducibility:** the scientific conclusion (for example, DA-VPT helps or
   hurts) must persist across independent seeds. A deterministic result at seed 42 alone does
   not establish this.

For model selection, checkpoint choice must be made by validation. The current table that
chooses between `best_acc.pt` and `best_kappa.pt` using test Accuracy is explicitly exploratory
and cannot be the final paper protocol.

## 2. Current anchor and operational facts

- Anchor: `output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/baselines/densetransformer`.
- It ran uninterrupted for 27 epochs. Timestamps show a concurrent MobileNetV2 job from the
  anchor's start until approximately E20, then a concurrent ConvPass job.
- Current runs use seed 42, real batch 8, BF16, NW8 and a 30-epoch OneCycle horizon.
- All 47 readable run `meta.json` artifacts containing `num_workers` say 8; no source/script/meta
  in this workspace says NW6.
- Current cgroup CPU quota is 8, although `nproc` reports the host view of 128. Two NW8 sessions
  therefore oversubscribe CPU.
- `seed_everything` sets Python/NumPy/Torch/CUDA seeds and cuDNN deterministic mode, but
  `torch.use_deterministic_algorithms(True)` is not enabled and
  `CUBLAS_WORKSPACE_CONFIG` is not pinned.
- DenseTransformer/common checkpoints store model, optimizer and scheduler, but do **not** store
  global RNG, sampler-generator state or worker RNG state. Resume is not bit-exact by design today.

## 3. If two concurrent sessions differ, possible causes

Concurrency by itself should normally change throughput, not the mathematical result: processes
have separate RNG and CUDA contexts, and DataLoader returns samples in sampler order regardless
of which worker finishes first. A difference must be localized rather than immediately attributed
to “two sessions”. The main candidates, in priority order, are:

1. **Not actually the same program.** Source was edited after the anchor; defaults absent from an
   old `meta.json`, pretrained files, CSV order, or dependency versions may differ.
2. **Different input stream.** Worker count, sampler-generator state, an extra pre-pass, different
   RNG consumption before loader iteration, or TorchIO/library behavior can change augmentation.
3. **Incomplete deterministic enforcement.** cuDNN flags are set, but strict deterministic
   algorithms and deterministic cuBLAS workspace are not. Conv3D/reduction/attention backward
   kernels can still expose nondeterminism; BF16 can amplify tiny numerical drift.
4. **CPU library threading.** With 16 train workers on an 8-CPU quota, thread scheduling changes.
   It should not change a correctly isolated RNG stream, but native/OpenMP transforms or reductions
   must be audited with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
5. **Resume discontinuity.** The baseline checkpoint omits every RNG/DataLoader state; a resumed
   E16 sees a restarted shuffle/augmentation stream even though model/optimizer/scheduler resume.
6. **Metric amplification rather than training failure.** A tiny logit change can flip several
   samples, change the validation-best epoch, and then produce a visibly different test Accuracy.
   Compare trajectory and hashes before comparing only the selected final checkpoint.
7. **Optimization instability.** Even a tiny legitimate numerical perturbation can grow over many
   nonlinear updates. This is statistical sensitivity, not evidence that CPU contention directly
   changed random augmentation.

MIG size or CPU contention alone is not a satisfactory explanation. Memory pressure may cause OOM
or slower execution; it should not silently create multi-percent changes under deterministic kernels.

## 4. Required audit ladder

### Level A — immutable run manifest

Every scientific run must save:

- exact command and complete config, including concurrency condition;
- SHA256 of relevant `.py` source, CSV and pretrained checkpoint;
- dataset manifest (relative path, byte size and preferably SHA256);
- `pip freeze`, Python, PyTorch, CUDA, cuDNN, TorchIO and NumPy versions;
- GPU/MIG identity, CPU quota, worker count, precision and deterministic flags.

Without this manifest, “same source/data/environment” is an assumption, not evidence.

### Level B — strict deterministic diagnostic

Before a long reproduction, run a short diagnostic with:

```text
PYTHONHASHSEED=42
CUBLAS_WORKSPACE_CONFIG=:4096:8
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
```

Use `num_workers=0` first. Save hashes for initial trainable weights, batch indices, augmented
input tensor, logits, loss, gradient after step 1 and model state after each epoch. Then repeat
with NW8. If strict mode raises on an unsupported operation, record the exact operation; do not
silently downgrade it.

### Level C — operational reproduction

Use the real NW8/BF16 protocol. Compare every replica against the original DenseTransformer
anchor at the same epoch:

- E1–E15 dual-session replicas versus anchor;
- E1–E15 solo replica versus anchor;
- E16–E20 resumed replicas versus uninterrupted anchor.

Resume is implicated only if a replica tracks the anchor through E15 and first diverges at E16.
If it already differs before E15, the later gap cannot be assigned specifically to resume.

The anchor's companion workloads were MobileNetV2 then ConvPass, while the new companion is another
DenseTransformer. This is a strong practical check, not a perfect causal estimate of companion type.

### Level D — scientific replication

After the pipeline is computationally controlled, run only the final baseline and selected method
with at least three fixed seeds, report mean ± standard deviation/CI, and use paired seed-wise deltas
for ablations. Exact seed-42 repeatability and multi-seed conclusion stability are both required.

## 5. Why DA-VPT batch 8 is weak in this dataset

DA-VPT uses Proxy-Anchor-style terms. For one layer and proxy `p`, the positive term has the form

```text
L_pos(p) = log(1 + sum_{i in positives(p)} exp[-alpha(sim(p,x_i)-margin)])
```

and the negative term has the analogous sum over negatives. The sum is **inside** the logarithm,
so four independent batch-8 backward passes are not equal to one batch-32 loss. Naive gradient
accumulation changes both the denominator and which proxies have positives.

Training distribution:

| KL | Count | Fraction | P(class absent at B=8) | P(absent at B=32) |
|---:|---:|---:|---:|---:|
| 0 | 2265 | 39.75% | 1.7% | ~0% |
| 1 | 1036 | 18.18% | 20.1% | 0.2% |
| 2 | 1494 | 26.22% | 8.8% | ~0% |
| 3 | 736 | 12.92% | 33.1% | 1.2% |
| 4 | 167 | 2.93% | **78.8%** | **38.6%** |

A random batch 8 contains all five grades only about **7.7%** of the time; even batch 32 does so
only about **60.4%** of the time. `ml_pool=tokens` creates many patch samples but repeats the same
patient label roughly 1000 times; it does not turn eight patients into a diverse batch of patients.

Therefore the main problem is not merely “8 versus 32”. It is **patient diversity and class-positive
coverage**, especially KL4.

## 6. Recommended solution: class-balanced cross-batch memory

Keep the physical MRI batch at 8 and add a train-only, per-layer FIFO memory of detached
representations:

```text
X_metric(layer) = concat(X_current_with_grad, stopgrad(memory[layer]))
Y_metric(layer) = concat(Y_current, memory_labels[layer])
```

Use separate class-balanced queues for mean patch features and CLS features. A starting point is
8 entries per KL class: 40 patients of effective history. Do not store all patch tokens; store one
mean patch vector and one CLS vector per patient per guided layer.

Approximate FP32 queue memory:

- ViT-B, 3 guided layers, D=768, two feature types, 40 entries: **~0.70 MiB**;
- 3DINO, 6 guided layers, D=1024, two feature types, 40 entries: **~1.88 MiB**.

This is conceptually aligned with [Cross-Batch Memory (CVPR 2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_Cross-Batch_Memory_for_Embedding_Learning_CVPR_2020_paper.html),
which motivates reuse of recent embeddings through slow feature drift. A queue/dictionary is also
the core device in [MoCo (CVPR 2020)](https://openaccess.thecvf.com/content_CVPR_2020/papers/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.pdf).

Important safeguards:

1. queue contains train samples only and is cleared between folds/runs;
2. save queue tensors, labels, patient IDs, FIFO pointers and update count in checkpoints;
3. deterministic enqueue order; avoid duplicate patient entries when practical;
4. warm up until every class has coverage, then ramp ML weight rather than switching abruptly;
5. queue features are detached: prompts see all queue examples, while only current-batch samples
   send ML gradients into adapters;
6. prefer `ml_pool=mean`; tokenwise repeated labels do not solve patient-level diversity;
7. call this “class-balanced XBM DA-VPT”, not exact batch-40 DA-VPT—features are stale/detached.

Because the backbone is frozen and only small adapters/prompts move, short-queue feature drift should
be milder than in full fine-tuning, but this remains an empirical assumption to validate.

## 7. Exact alternative: gradient cache with virtual batch 32

If exact current-model batch-32 metric gradients are required, use a two-pass gradient-cache method:

1. run four microbatches of 8 without retaining encoder graphs and cache layer representations;
2. concatenate 32 representations and differentiate the single global metric loss with respect to
   those representations;
3. replay each microbatch with the identical augmented inputs/RNG and backpropagate its cached
   representation gradient;
4. perform one optimizer/scheduler step after all four replays.

This follows the principle in [Scaling Deep Contrastive Learning Batch Size under Memory Limited
Setup (RepL4NLP 2021)](https://aclanthology.org/2021.repl4nlp-1.31.pdf). It is much closer to exact
batch 32 than a stale queue, but costs roughly an additional forward pass, complicates replay of
TorchIO augmentation/dropout, and must combine task-loss scaling carefully. It is the validation
reference, not the first engineering choice.

## 8. Options that are not equivalent

| Method | VRAM | Gives cross-batch positives/negatives? | Gradient to old samples? | Recommendation |
|---|---:|---:|---:|---|
| Naive accumulation 4×8 | low | No | current microbatch only | Do not call it batch 32 |
| Random physical batch 32 | very high | Yes | Yes | Still misses KL4 often |
| Balanced batch sampler | same/high | Within batch | Yes | Useful ablation, but distorts task sampling |
| Class-balanced XBM queue | negligible | Yes, stale | No | **Recommended first** |
| Gradient cache 4×8 | low VRAM, high compute | Yes, current | Yes via replay | Exact-reference implementation |
| EMA class centroids only | negligible | Five prototypes, little diversity | No | Secondary simplification |

## 9. Minimal decision experiment

After backbone/loss are fixed, use paired seeds and keep all other DA-VPT settings fixed:

1. raw VPT without ML;
2. current DA-VPT, natural physical B=8;
3. DA-VPT + class-balanced queue, 4 entries/class (effective history 20);
4. DA-VPT + class-balanced queue, 8 entries/class (effective history 40);
5. winner of 3/4 with ML sample branch detached from adapters (prompt/head still learn), to test
   whether the ML gradient harms the adapters.

Only if the queue helps and exactness matters should one pay for a gradient-cache batch-32 reference.
Do not add all queue sizes, layer ranges and ML weights into one factorial sweep before this gate.

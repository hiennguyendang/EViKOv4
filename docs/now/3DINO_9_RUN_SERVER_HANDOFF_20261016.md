# 20GB server handoff: nine native-3DINO prompt runs

> Date: 2026-10-16.
>
> Scope: implementation and execution handoff for the nine confirmed native
> 3DINO runs. All runs use seed 42 and the current 20GB R1 migration protocol.
>
> This document is for the coding/execution agent on the server. It does not
> authorize inventing paths, changing the protocol, or launching detached jobs
> before preflight admission.

## 1. Current implementation status

The local checkout now contains the code path for the nine requested runs:

| Component | Role |
|---|---|
| code/baselines/densetransformer_3dino/src/instance_prompts.py | Image-dominant generator and class-group SDPA mask |
| code/baselines/densetransformer_3dino/src/model.py | Integrates vanilla DVPT, DA-VPT, 0/45 instances, mask and candidate heads |
| code/eviko_conv/backbone.py | Adds optional SDPA attention mask support; default no-mask behavior is unchanged |
| code/baselines/densetransformer_3dino/train.py | Exposes the new instance flags and validates incompatible combinations |
| code/baselines/common/runner.py | Records instance architecture/gate metadata in meta.json |
| code/baselines/densetransformer_3dino/tests/test_image_instance_prompts.py | Generator, mask and tiny-model shape/gradient tests |
| code/run_3dino_image_instance_ablation.sh | Serial, idempotent nine-run R1 queue |

Local checks already completed:

- Python syntax compilation passed for the modified Python files.
- Bash syntax check passed for the queue script.
- git diff --check passed.
- The local Windows Python environment does not contain PyTorch, so pytest must
  be run with the server venv.

Campaign status:

- the nine-run design is confirmed;
- the local implementation and serial launcher are ready;
- no scientific run from this queue has been launched locally or added to the
  live results table;
- server-side preflight, admission smoke and artifact review are still required
  before the first result is considered valid.

Do not replace the new branch with the older generator_litegru or ViaPT path.
Those are different experiments.

## 2. Required reading order

The agent must read these files before changing a command or source file:

1. Root AGENTS.md: workspace rules and source-of-truth hierarchy.
2. docs/now/README.md: current project handoff and server conventions.
3. docs/now/20GB_MIGRATION_CURRENT_STATUS_20260921.md: actual 20GB server,
   environment, data/checkpoint locations and current R1 migration decisions.
4. docs/now/3DINO_IMAGE_DOMINANT_DAVPT_45_INSTANCE_SPEC_20261016.md: agreed
   architecture, nine-run matrix, mask, generator and head semantics.
5. code/PROTOCOL.md: official protocol and reproducibility constraints.
6. docs/now/REPRODUCIBILITY_AND_DAVPT_BATCH.md: worker, batch, metric-loss and
   replay caveats.
7. docs/now/DAVPT_3DINO_W24_SELECTION_PROVENANCE.md: provenance of B2 and its
   coefficient/metric settings.
8. docs/now/3DINO_DENSETRANSFORMER_DAVPT_TECHNICAL_SPEC_20261012.md: native
   3DINO, v3 adapters, DenseBus and old DA-VPT terminology.
9. docs/now/HUNGPH_LIVE_RESULTS_20GB.md: existing result rows; do not overwrite
   or reinterpret them as the new ablation results.

When documents disagree, use the actual command, meta.json, logs and artifacts
first, then code/PROTOCOL.md and source, then generated live results, then
design docs.

## 3. The nine runs

All rows use:

~~~text
seed 42
mode R1
native 3DINO ViT-L/24
data_pipeline ijepa_r1
train batch 8
eval batch 4
BF16 AMP
num_workers 4  (val/test become 2 in common/data.py)
30 epochs, patience 10, no early stop before E25
Adam lr 1e-4, weight decay 0
OneCycle max_lr 3e-4, pct_start .2, div_factor 10, final_div_factor 1000
gradient clip 1
focal gamma 1.2
validation Accuracy checkpoint selection
one test evaluation after selection
~~~

### Family A: existing adapters plus original vanilla DVPT

1. 3DINO DenseBus concat + hybrid vanilla DVPT.
2. 3DINO DenseBus weighted-sum + hybrid vanilla DVPT.

These rows use the existing code path:

~~~text
--adapter_mode v3_legacy_exact
--prompt_mode dvpt
--num_prompts 50
--use_prompt_ml absent
--instance_prompt_mode off
~~~

They keep both existing v3 adapter branches. The only intended factor between
the two rows is DenseBus concat versus DenseBus weighted-sum. The original
vanilla DVPT prompt update MLP, prompt count and native DVPT head remain in
control. Do not add DA-VPT base prompts, the new 45-instance generator, the
new class-group mask or the new shared candidate head.

### Family B: no-adapter B2 plus 45 image-conditioned instances

3. 3DINO no-adapter DA-VPT B2 + 45 instance, masked, shared head.
4. 3DINO no-adapter no-masking DA-VPT B2 + 45 instance, shared head.
5. 3DINO no-adapter DA-VPT B2 + 45 instance, masked, no-head.
6. 3DINO no-adapter no-masking DA-VPT B2 + 45 instance, no-head.

The common B2 arguments are:

~~~text
--adapter_mode none
--prompt_mode davpt
--num_prompts 5
--guided_prompts 5
--use_prompt_ml
--ml_beta 0.05
--ml_lambda 0.05
--ml_last_n 1
--task_grad_to_prompt on
--last_prompt_to_head off
--prompt_head_mode cls
--instance_prompt_mode image_dominant
--instance_prompt_count 45
~~~

The generator is the new block-0 image-dominant path:

~~~text
patch tokens [B,1000,1024]
-> reshape [B,1024,10,10,10]
-> depthwise Conv3D
-> pointwise Conv3D 1024 -> 128
-> spatial mean
-> nine shared image slots
-> combine every slot with every one of five base prompts
-> initial gate 0.80 image / 0.20 base
-> [B,5,9,1024] -> flatten to 45 tokens
~~~

The generator is called once before block 0. There is no PCA, no per-layer
generator and no new Q/K/V parameter. Instance tokens remain in the sequence
and receive ordinary MHSA/MLP residual updates in later blocks.

Run 3 and run 4 use the new shared candidate head:

~~~text
for each class c:
  concatenate final CLS, final base[c], mean(final instances[c,1..9])
  apply one shared Linear(3072 -> 1)
produce five logits by five scorer calls
~~~

Run 5 and run 6 still generate and propagate all 45 instance tokens, but use
the old CLS-only Linear(1024 -> 5) head. This isolates whether the new head is
using the instance branch.

The mask is controlled only by:

~~~text
--instance_prompt_mask on
--instance_prompt_mask off
~~~

With the mask on, prompt queries can attend to real tokens and their own
class-group prompts, but not to another class group's prompts. Real-token
queries can attend to all real tokens and all prompt groups. With the mask
off, the prompt sequence uses ordinary full MHSA. The mask never uses the
ground-truth label.

### Family C: no-adapter B2 plus zero instances

7. 3DINO no-adapter DA-VPT B2 + 0 instance, masked, reduced shared head.
8. 3DINO no-adapter no-masking DA-VPT B2 + 0 instance, reduced shared head.
9. 3DINO no-adapter DA-VPT B2 + 0 instance, masked, no-head.

These use the same B2 arguments as Family B, but:

~~~text
--instance_prompt_mode image_dominant
--instance_prompt_count 0
~~~

Zero instance bypasses the generator completely. It still keeps the five
deep DA-VPT base prompts. The reduced shared head is:

~~~text
for each class c:
  concatenate final CLS and final base[c]       # 2048 dimensions
  apply one shared Linear(2048 -> 1)
produce five logits by five scorer calls
~~~

The no-head row uses the old CLS-only Linear(1024 -> 5) head. With zero
instances, the enabled mask only separates the five base prompts by class.

The tenth combination, zero instance plus no-head plus no-masking, is not part
of this queue because it is considered redundant with the ordinary DA-VPT
control. Do not launch it unless the existing control artifact is missing or
its architecture is found to differ.

## 4. Source code map

### 4.1 Existing model path

Read code/baselines/densetransformer_3dino/src/model.py carefully.

Important existing behaviors:

- DenseTransformer3DINO builds native 3DINO ViT-L/24 and v3-legacy adapters.
- adapter_mode=none removes both adapter branches and the DenseBus state.
- prompt_mode=davpt creates RawDeepPrompts, one five-prompt base set per layer.
- prompt_mode=dvpt is the existing vanilla DVPT implementation with its own
  persistent prompt tokens and per-layer DVPT update MLP.
- use_prompt_ml activates the existing DA-VPT metric loss on the guided base
  prompts and uses the B2 mapping when guided_prompts=5.
- default old prompt-free and vanilla modes must remain behaviorally unchanged.

### 4.2 New instance path

Read code/baselines/densetransformer_3dino/src/instance_prompts.py.

The generator returns class-conditioned instance prompts with shape
[B, 5, 9, 1024]. The model flattens this to [B, 45, 1024] for MHSA.
The generator has no class-label input. All five class groups are generated
for every sample at training and inference.

The mask builder returns a boolean SDPA mask where True means allowed. Verify
this polarity against the installed PyTorch version; do not assume the
polarity of another attention API.

### 4.3 Attention

Read code/eviko_conv/backbone.py and the structured masked-attention helper in
code/baselines/densetransformer_3dino/src/model.py. Native attention accepts
an optional attn_mask for general callers. The new image-dominant path uses a
more memory-safe equivalent: one fused SDPA call for real-token queries and
one fused SDPA call per class prompt group. The no-mask call remains the old
SDPA call. Do not materialize attention probabilities of shape
[B, heads, N, N].

### 4.4 Training and artifacts

Read:

~~~text
code/baselines/densetransformer_3dino/train.py
code/baselines/common/config.py
code/baselines/common/data.py
code/baselines/common/runner.py
code/baselines/common/engine.py
code/baselines/common/checkpoint.py
code/baselines/common/viz.py
~~~

The runner already owns:

- dataloader construction and worker seeding;
- optimizer and OneCycleLR;
- validation checkpoint selection;
- checkpoint resume;
- test evaluation;
- curves and metrics;
- meta.json and trainable_only.pth.

The new model kwargs are saved in meta.json. The runner also records the
latest instance architecture/gate diagnostics under
instance_prompt_diagnostics.

### 4.5 Queue

Read code/run_3dino_image_instance_ablation.sh. It is deliberately serial:
one Python training process at a time. It refuses to reuse a non-empty output
directory unless a completed test artifact exists or
ALLOW_EXISTING_OUTPUT=1 is explicitly set after provenance review.

The script uses environment variables instead of assuming server paths:

~~~text
EVK_ROOT
EVK_PYTHON
EVK_CSV
EVK_DATA_ROOT
EVK_3DINO_CKPT
EVK_OUTPUT_ROOT
~~~

Do not hardcode local Windows paths into the server command.

## 5. Server preflight before any training

The agent must stop and resolve paths if any check fails.

### Environment and resource checks

~~~bash
cd <repository-root>
test -f code/PROTOCOL.md
test -f docs/now/20GB_MIGRATION_CURRENT_STATUS_20260921.md
test -f "$EVK_CSV"
test -d "$EVK_DATA_ROOT"
test -f "$EVK_3DINO_CKPT"
"$EVK_PYTHON" -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
nvidia-smi
nproc
cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
free -h
df -h
~~~

The displayed host CPU count is not the quota. The cgroup quota is the
admission value. Keep one training process only. The current 20GB migration
contract uses four training workers; common/data.py derives two validation and
test workers.

### Dataset and checkpoint checks

Verify:

- CSV SHA256 against the current server status document;
- train/validation/test counts 5,698 / 815 / 1,636;
- one MRI NPZ has key data, shape 120 x 160 x 160 and expected dtype;
- native 3DINO checkpoint inspection reports dimension 1024 and depth 24;
- the checkpoint hash is recorded in the run manifest;
- the data pipeline is explicitly ijepa_r1;
- no ground-truth label is passed to the instance generator or mask builder.

If paths or hashes differ, update the run manifest and ask for confirmation
before treating the run as a continuation of this campaign.

### Code and unit tests

Use the server venv, not the shell default Python:

~~~bash
export PYTHONPATH="$EVK_ROOT/code:$EVK_ROOT/code/baselines"
"$EVK_PYTHON" -m pytest -q \
  code/baselines/densetransformer_3dino/tests/test_image_instance_prompts.py \
  code/baselines/densetransformer_3dino/tests/test_davpt_w24.py
"$EVK_PYTHON" -m py_compile \
  code/baselines/densetransformer_3dino/src/instance_prompts.py \
  code/baselines/densetransformer_3dino/src/model.py \
  code/baselines/densetransformer_3dino/train.py
~~~

Before full training, run a one-batch or one-epoch temporary admission for at
least run 3. Its output must be outside the scientific output root and must
not be added to the results table. Confirm:

- logits have shape [B,5];
- 45-instance sequence length is 1051;
- zero-instance masked sequence length is 1006;
- trainable parameters receive finite gradients;
- peak reserved VRAM is below the 20GB slice limit;
- SDPA completes without materializing full attention probabilities;
- mask polarity is correct.

## 6. Launch command

After preflight, run the queue serially:

~~~bash
export EVK_ROOT=/network-volume/evk
export EVK_PYTHON=/network-volume/evk/.venv/bin/python
export EVK_CSV=/network-volume/data/unified_xray_mri_label.csv
export EVK_DATA_ROOT=/network-volume/data/SAG_3D_DESS_v2_full/MRI_Numpy
export EVK_3DINO_CKPT=/network-volume/pretrained/3dino_vit_weights.pth
export EVK_OUTPUT_ROOT=/network-volume/evk/output/3dino_image_instance_r1_seed42

bash code/run_3dino_image_instance_ablation.sh
~~~

The values above are historical examples from the 20GB migration status, not
permission to assume that the new server has the same paths. Resolve them
during preflight.

The script runs one process at a time. Do not add a second queue master,
watcher or detached copy. If a run stops, inspect its command.txt, logs,
meta.json and process identity before resuming. Do not start a replacement
based only on a missing checkpoint; the output may contain a valid test
artifact.

## 7. Required output review for every run

A run is admitted to the comparison only when it has:

- command and environment capture;
- source, data and pretrained-checkpoint hashes;
- config and model kwargs in meta.json;
- trainable parameter count;
- peak VRAM and runtime;
- best validation Accuracy and validation QWK;
- validation-selected checkpoint provenance;
- one test evaluation;
- Accuracy, QWK, MAE, RMSE, off-by-one Accuracy, macro/per-class AUC,
  macro/per-class F1 and confusion matrix;
- predictions/probabilities and training/validation curves;
- instance_prompt_diagnostics for the image-dominant branch.

Check the model kwargs before reading any score. In particular:

- no-adapter rows must report adapter_mode=none;
- Family A must report prompt_mode=dvpt and instance_prompt_mode=off;
- 45-instance rows must report count=45;
- zero-instance rows must report count=0;
- no-mask rows must report mask=false;
- no-head rows must report head=cls;
- shared-head rows must report head=shared.

Do not choose a checkpoint using test metrics. Do not combine metrics from
best_acc.pt and best_kappa.pt. Do not merge Family A vanilla DVPT results
into the causal mask/head table for Families B and C.

## 8. Failure handling

- If an import, path or checkpoint check fails, stop and report the exact
  failing command.
- If the mask causes an SDPA backend change or an OOM, record peak memory and
  do not silently reduce batch size or turn off BF16.
- If a run fails after partial output, inspect the existing artifact before
  rerunning. Preserve it.
- If the server CPU quota differs from the 20GB status, record the new worker
  admission decision before launch.
- If a source file differs from this checkout, record its hash and ask whether
  the server should use the uploaded source snapshot.
- If the test artifact exists but checkpoint files were not downloaded, treat
  the test as completed only after verifying the command, log and metadata.
- Never use test Accuracy to tune the mask, head or generator during this
  nine-run queue.

## 9. Scientific interpretation

The planned comparisons are:

1. Runs 1 versus 2: DenseBus mixing under original vanilla DVPT.
2. Runs 3 versus 4: class-group mask effect with the new 45-instance branch
   and shared candidate head.
3. Runs 5 versus 6: mask effect when the 45-instance branch is ignored by
   the final head.
4. Runs 3 versus 5 and 4 versus 6: shared candidate head versus CLS-only head.
5. Runs 7 through 9: base-prompt controls and the contribution of the generator
   and 45 instance prompts.

Family A uses a different prompt architecture and is a separate benchmark
family. It must not be presented as a clean single-factor comparison with
Families B and C.



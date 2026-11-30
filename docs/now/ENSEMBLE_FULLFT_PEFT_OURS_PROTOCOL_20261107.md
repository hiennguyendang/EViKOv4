# Ensemble protocol: Full fine-tuning, PEFT and EViKO candidates

Status: approved design for the ensemble campaign.

Date: 2026-11-07.

Statistical-comparison addendum: see
`docs/now/STATISTICAL_COMPARISON_PLAN_20261114.md` for the paired tests,
Holm correction, test-selection caveat, and the planned Ours/no-Ours ensemble
contrasts. This addendum does not change the validation-only ensemble recipe
selection rules below.

CV amendment: 2026-11-08. The validation ensemble procedure is fixed to
repeated, patient-grouped stratified 4-fold CV with five repeats.

This document records the ensemble decisions discussed with Hữu Hùng. It
defines how candidate checkpoints are selected, how ensemble tuning is done,
how seeds are handled, and what may be reported on the test set. It does not
replace the individual run manifests, `code/PROTOCOL.md`, or the actual
checkpoint metadata.

## 1. Scientific hypothesis

Different learners may attend to different visual evidence and therefore make
different errors on the same MRI volume. If their errors are complementary,
combining their class-probability vectors may improve performance over every
single learner.

The ensemble experiment tests this hypothesis at the prediction level. It is
not a replacement for the single-model comparison and does not make a model
scientifically strong merely because it receives a large ensemble weight.

The main questions are:

1. Do full fine-tuning learners complement one another?
2. Do PEFT learners and EViKO/Ours learners complement one another?
3. Does a hybrid full-FT + PEFT/Ours ensemble perform better than either
   family alone?
4. Does the selected combination remain strong across seeds?
5. Does Best Ours contribute consistently, rather than only on one seed?

## 2. Decisions fixed for this campaign

### 2.1 Candidate pool

All four Ours configurations are included in the candidate pool. We do not
reduce Ours to one manually selected `Best Ours` before the ensemble search.
The validation search can discover which Ours configuration is useful alone,
which is redundant, and which is complementary to another learner.

The four Ours candidates are:

1. native 3DINO + DenseBus concat;
2. native 3DINO + DenseBus weighted sum;
3. native 3DINO + DenseBus concat + DA-VPT;
4. native 3DINO + DenseBus weighted sum + DA-VPT.

The PEFT DA-VPT baseline is fixed to the existing `B2_c050` configuration.
The existing run manifest is the authority for its exact adapter and DenseBus
settings. Do not silently replace it with a no-DenseBus run, another `c` value,
`G2`, `E1`, or one of the four Ours configurations.

The identifier is written as `B2_c050` because this is the existing repository
naming convention. If an artifact uses a shortened `B2_c05` label, verify its
manifest before treating it as the same run.

### 2.2 Full fine-tuning candidates

The Full-FT-only ensemble pool contains:

1. DenseNet121 pretrained with MoCo;
2. ResNet18 pretrained with MoCo;
3. native 3DINO full fine-tuning;
4. ImageNet-21k ViT-L full fine-tuning;
5. SuPreM Swin full fine-tuning.

The exact model variant, pretrained source, R1 pipeline, and seed must come
from each run's `meta.json`, command artifact, and run manifest.

### 2.3 PEFT and Ours candidates

The PEFT/Ours pool contains:

1. Adaptformer;
2. Convpass;
3. vanilla DVPT;
4. DA-VPT `B2_c050`;
5. 3DINO + DenseBus concat;
6. 3DINO + DenseBus weighted sum;
7. 3DINO + DenseBus concat + DA-VPT;
8. 3DINO + DenseBus weighted sum + DA-VPT.

The DA-VPT baseline and the Ours DA-VPT variants must remain separately named.
They are not interchangeable just because both use a B2-style metric-guided
prompt path.

### 2.4 Hybrid candidates

The hybrid pool is the union of the five Full-FT candidates and the eight
PEFT/Ours candidates, for a maximum of 13 candidate models.

The search must include the empty-family alternatives implicitly by allowing
any non-empty subset of the relevant pool. It must not assume that adding more
models always improves the result.

## 3. Fixed base protocol

Every component model must use its declared individual-run protocol. Ensemble
inference must not alter model preprocessing, class mapping, or checkpoint
selection.

Unless an existing run manifest explicitly records another approved value, the
ensemble campaign assumes:

| Item | Requirement |
|---|---|
| mode | R1 data pipeline; five KL classes `0,1,2,3,4` |
| preprocessing | exactly the preprocessing used by that component run |
| checkpoint selection | validation Accuracy-selected `best_acc.pt` |
| test usage | test is not used for model, combination, or weight selection |
| sample alignment | all models infer the same samples in the same order, verified by IDs/paths |
| outputs | class probabilities, predicted labels, and sample identifiers |

Do not mix predictions produced by different CSVs, split definitions,
preprocessing contracts, or class-order conventions.

## 4. What is an ensemble input?

For a sample `x`, each model must provide a five-dimensional probability
vector:

```text
p_m(x) = [P(KL=0), P(KL=1), P(KL=2), P(KL=3), P(KL=4)]
```

The primary ensemble input is `probs`, not only the final `predictions`.
Hard voting can use final labels, but mean, median, weighted voting, and
meta-learners require probabilities or logits.

Every prediction artifact should contain:

```text
sample_ids or sample_paths
labels       # validation only, optional on test
predictions
probs        # shape [N, 5]
```

The current common test evaluator writes `predictions.npz` containing
`predictions`, `labels`, and `probs`. It does not currently write validation
predictions automatically. A separate validation-inference step must create a
corresponding `val_predictions.npz` before ensemble tuning.

Sample IDs are required for audit. Matching arrays only by position is allowed
only after the evaluator has verified that all datasets have identical IDs in
identical order.

## 5. Ensemble methods

### 5.1 Hard voting

Each model contributes one vote for its argmax class. The class with the most
votes is selected. Weighted hard voting may assign a non-negative vote weight
to each model.

Advantages:

- simple and easy to explain;
- insensitive to poorly calibrated probability magnitudes.

Limitations:

- discards confidence;
- treats KL0 versus KL1 and KL0 versus KL4 as equally distant;
- can be unstable when there is a tie.

### 5.2 Soft voting with mean

The default soft ensemble is:

```text
p_ens = mean(p_1, ..., p_M)
prediction = argmax(p_ens)
```

This should be the first ensemble baseline and must always be included in the
search results.

### 5.3 Soft voting with median

Take the coordinate-wise median of the probability vectors. The resulting
vector should be renormalized to sum to one before metrics are calculated.

Median voting is useful as a robustness check when one learner produces
extreme or poorly calibrated probabilities. It is not automatically expected
to outperform the mean.

### 5.4 Weighted soft voting

The weighted soft ensemble is:

```text
p_ens = sum_i(w_i * p_i)
```

with:

```text
w_i >= 0
sum_i(w_i) = 1
```

Weights are tuned on validation data only. The search must record the full
weight vector, including zero-weight candidates. A model with a high weight is
not automatically proven to be the causal source of the gain; correlated
models can make weights unstable or interchangeable.

The following diagnostics are mandatory for a weighted ensemble:

- single-model score for every component;
- ensemble score with all models;
- leave-one-out score after removing each component;
- weight vector;
- validation score sensitivity when each weight is perturbed;
- weight vector and score for every final seed.

### 5.5 Meta-learner / stacking

The meta-learner receives concatenated model probabilities:

```text
[p_1, p_2, ..., p_M] -> meta-learner -> KL prediction
```

The first implementation should use a regularized, low-capacity Logistic
Regression or linear classifier. An MLP is not the default because the
validation set is small relative to the number of candidate combinations.

The meta-learner must never be fitted on test labels. Its fitted parameters,
feature order, class order, regularization and training split must be saved.

For this campaign, do not train the meta-learner on in-sample predictions
generated by full-train candidate checkpoints. Those checkpoints have seen
the training samples. The strict option is to generate out-of-fold (OOF)
training probabilities by fitting candidate models on fold subsets and
predicting the held-out fold. The lower-cost option is to use the already
trained candidates' probabilities on validation; this does not require
retraining candidate models, but validation then serves as meta-learner fitting
data and must be cross-validated for selection.

Validation predictions from `best_acc.pt` have a qualification: the checkpoint
itself was selected using validation labels. Cross-validation over the cached
probabilities measures the meta-learner's fit/selection behavior conditional
on those checkpoints; it does not undo the earlier checkpoint selection.
The untouched test set remains the final evaluation.

## 6. Search schedule

The ensemble search is performed in three stages.

### Stage A: Full-FT-only tuning

Search only the five Full-FT candidates:

```text
DenseNet MoCo
ResNet MoCo
3DINO full FT
ViT-L full FT
Swin full FT
```

There are at most `2^5 - 1 = 31` non-empty subsets before considering the
ensemble method and weight search.

### Stage B: PEFT/Ours tuning

Search the eight PEFT/Ours candidates:

```text
Adaptformer
Convpass
DVPT
DA-VPT B2_c050
Ours-1
Ours-2
Ours-3
Ours-4
```

There are at most `2^8 - 1 = 255` non-empty subsets.

### Stage C: Hybrid tuning

Search the union of all 13 candidates. There are at most:

```text
2^13 - 1 = 8,191
```

non-empty subsets before method and weight variants.

For every stage, evaluate at least:

1. hard voting;
2. unweighted soft mean;
3. soft median;
4. constrained weighted soft voting.

Meta-learning is an additional method, not a replacement for the simple
baselines. The search must not literally enumerate infinitely many continuous
weight vectors. It should use a declared constrained optimizer, a declared
grid, or a reproducible coordinate/simplex search.

## 7. Validation selection and Top 5

The primary ensemble ranking metric is cross-validated validation Accuracy,
matching the current project checkpoint-selection protocol. Ties or near-ties
should be resolved using cross-validated QWK, then macro AUC and macro F1 as
secondary diagnostics.

### Recommended validation CV split

The validated split contains 815 MRI volumes. For fitting and comparing
weighted voting or a low-capacity meta-learner from cached validation
probabilities, use **repeated patient-grouped stratified 4-fold CV**:

| Quantity | Per fold, approximately |
|---|---:|
| meta-learner fit portion | 611 volumes (about 3/4) |
| held-out scoring portion | 204 volumes (about 1/4) |
| folds per repeat | 4; every volume is held out once |
| repeats | 5, with a new deterministic fold assignment each repeat |

Four folds provide about a 3:1 fit/evaluation ratio while keeping the held-out
fold larger than in five-fold CV, which is useful when rare KL grades make
per-fold metrics noisy. The exact class counts must be computed from the pinned
validation CSV before running. Use KL-grade stratification and ensure every
volume belonging to the same patient is assigned to the same fold (for example,
with a patient-grouped stratified splitter). If the CSV does not expose a
reliable patient/group ID, resolve that mapping before CV; do not infer group
identity from row order or filenames without verification. Use identical fold
assignments for every candidate model and ensemble method within a repeat.

The CV root seed should match the common candidate seed used for ensemble
tuning. For the current seed-42 tuning bundle, use split seeds **42, 43, 44,
45, 46** for repeats 1–5. These are CV split seeds: they do not change the
candidate checkpoints, their training seeds, or augmentation. Save the fold
indices and split hashes, and verify that each repeat produces a different
partition. If a generated partition duplicates an earlier repeat, advance the
split seed deterministically and record the replacement.

For each repeat, concatenate the four held-out predictions and calculate the
metrics once on all 815 volumes. Report the mean and sample SD across the five
repeat-level scores. Do not treat the five repeat predictions for one patient
as five independent observations. Record split seeds, fold indices, per-fold
class support, and patient/group IDs in the ensemble manifest.

The CV fit is only for the ensemble layer: candidate probabilities are
precomputed once, so this procedure does not retrain or re-infer the image
models for every fold. After selecting a method and configuration, refit its
weights/meta-learner on all 815 validation predictions, freeze it, and run the
test set once.

Repeated 4-fold CV is the recommended practical tuning scheme, not a guarantee
against selection bias after searching thousands of subsets and weight
settings. Keep the learned ensemble low-capacity and the search procedure
declared. If CV scores themselves are to be presented as an unbiased estimate
of the entire search-and-selection procedure, use nested CV. The final test
result must remain untouched by all tuning decisions.

The search produces a ranked table containing at least:

- stage: Full-FT, PEFT/Ours, or Hybrid;
- component model names;
- method;
- weights or meta-learner identifier;
- validation Accuracy;
- validation QWK;
- validation MAE/RMSE;
- off-by-one Accuracy;
- macro/per-class AUC;
- macro/per-class F1;
- confusion matrix path;
- tuning seed;
- prediction artifact hashes.

Select the Top 5 configurations by repeated-CV validation performance for the predeclared
test evaluation. “Top 5” means five ensemble configurations, not five
individual models.

The five test results may all be reported, but the test score must not be used
to select a new winner among them. The primary paper claim should be tied to
the validation-selected configuration. Choosing whichever of the five happens
to have the highest test score would be test-set selection.

## 8. Seed protocol: the part that is easy to confuse

### 8.1 Tuning seed

The first ensemble search uses one common seed across all candidate models.
For example, a tuning bundle must look like:

```text
DenseNet seed 42
ResNet seed 42
DVPT seed 42
DA-VPT B2_c050 seed 42
each Ours candidate seed 42
```

Do not combine DenseNet seed 43, DVPT seed 42, and Ours seed 44 while calling
the bundle a same-seed ensemble.

The tuning seed must be a seed for which every candidate used by that search
stage has a valid checkpoint. If the only complete common seed is 42, then the
tuning seed is 42. If several common seeds exist, the chosen tuning seed must
be recorded before test evaluation and selected using validation evidence only.

“Best seed” means the best common, fully covered seed under the declared
validation rule. It does not mean choosing a separate best seed independently
for every model and then mixing them into one ensemble.

### 8.2 Final multi-seed evaluation

After the Top 5 structures and weights are fixed, evaluate each selected
ensemble on other common seeds:

```text
all component models at seed 42 -> ensemble-42
all component models at seed 43 -> ensemble-43
all component models at seed 44 -> ensemble-44
...
```

Freeze the selected component set, method, and hyperparameters from the tuning
stage. For each model-training seed, fit any learned ensemble parameters on
the validation predictions from the matching candidate pair, then evaluate
that fitted recipe on the matching test predictions. This measures the
predeclared fitting procedure across independently trained candidate pairs.
The selected methods and hyperparameters stay fixed; fitted weights or
meta-learner parameters may differ across seeds because each seed has different
validation predictions.

The final report contains one score per seed and:

```text
mean = arithmetic mean across ensemble seed scores
std  = sample standard deviation across ensemble seed scores
n    = number of valid common seeds
```

If a component has no checkpoint for a seed, that seed cannot be silently
filled with a different seed. Either run the missing component seed or reduce
the common seed set and report the reduced `n`.

Do not pool predictions from different model seeds as independent rows: the
same validation patients recur across seeds. The shared seed-42 fitted recipe
may be reported as a separate transfer analysis, but do not mix it with the
primary per-seed-refit mean/std result.

### 8.3 Test discipline

Test labels are not used for:

- choosing the tuning seed;
- selecting the candidate subset;
- fitting ensemble weights;
- fitting a meta-learner;
- choosing the primary one among the Top 5.

For every declared final seed, the selected ensemble is run on test once and
its full metrics/artifacts are retained.

## 9. Checkpoint and artifact requirements

### 9.1 Required component files

For every component model and every seed used in the final ensemble, collect:

- validation-selected `best_acc.pt`;
- `meta.json`;
- original run command or `command.txt`;
- run manifest, when present;
- source/config/data/pretrained hashes;
- pretrained backbone file when the checkpoint is PEFT or trainable-only;
- validation prediction artifact;
- test prediction artifact.

`last.pt`, optimizer state, and `best_kappa.pt` are not required for primary
inference unless a separate checkpoint-selection ablation is declared.

For PEFT checkpoints, `best_acc.pt` may contain only trainable parameters. The
exact frozen pretrained backbone must therefore be available and loaded before
the PEFT state is applied. A trainable-only file without its backbone is not a
complete inference package.

### 9.2 Required prediction files

Each component should provide:

```text
val_predictions.npz
test_predictions.npz or test_evaluation/predictions.npz
```

Each file should include:

```text
sample_ids or sample_paths
predictions
probs
labels       # required for validation; optional for test artifact handling
```

The existing common evaluator already saves test probabilities and labels in
`test_evaluation/predictions.npz`. Validation inference is not automatically
saved by the current common runner and must be generated separately.

### 9.3 Ensemble output files

The local ensemble job should write:

```text
ensemble_manifest.json
candidate_alignment.json
ensemble_search_results.csv
ensemble_search_results.json
top5_ensemble_configs.json
<stage>/<config>/validation_metrics.json
<stage>/<config>/test_metrics.json
<stage>/<config>/weights.json
<stage>/<config>/predictions.npz
<stage>/<config>/confusion_matrix.png
```

For meta-learners, also save the fitted model, feature order and fitting
split. Every result must identify the component checkpoint and seed used for
each input column.

## 10. Recommended local workflow

1. Build a manifest of all available component runs and verify that each one
   is R1, five-class, and validation-selected.
2. Load the validation probabilities and verify sample IDs across all models.
3. Count validation samples by KL and verify patient/group assignments.
4. Generate and save five deterministic patient-grouped stratified 4-fold
   split repeats, using the common candidate seed as the CV root seed.
5. Select one common tuning seed with complete candidate coverage.
6. Run Full-FT-only ensemble search using the same repeated folds.
7. Run PEFT/Ours ensemble search using the same repeated folds.
8. Run the hybrid search using the same repeated folds.
9. Save the repeated-CV-ranked Top 5 without looking at test labels.
10. Refit the selected ensemble weights/meta-learner on all 815 validation
    predictions and freeze the resulting configurations.
11. Collect the same component models at every available common seed.
12. Run fixed-recipe validation/test inference for each seed.
13. Report per-seed results and mean +/- sample SD.
14. Perform leave-one-out and weight-stability analysis for Best Ours.

All probability arrays must be loaded locally in the same order. Re-running
training is unnecessary for ensemble arithmetic if the correct prediction
artifacts already exist.

## 11. Interpretation and claim boundaries

The strongest defensible positive result would be:

> A predeclared ensemble of complementary full-FT, PEFT, and EViKO learners
> improves over the individual models and retains the improvement across
> common seeds under the fixed R1 protocol.

If an Ours model receives a non-zero and stable weight, improves the ensemble
in leave-one-out analysis, and appears across seeds, it supports a claim that
Ours contributes complementary information.

If Ours receives the largest weight, this is supporting evidence about the
validation ensemble, not by itself a causal attribution of the full gain.

If the best hybrid ensemble does not contain Ours, report that result rather
than silently changing the candidate pool. It would mean that the current
Ours predictions were redundant or less complementary under this ensemble
protocol, even if an Ours model remains strong as a standalone learner.

The ensemble result must always be reported alongside the single-model table.
An ensemble can improve prediction performance while hiding which architecture
or training method is responsible for the underlying representation quality.

## 12. Open implementation requirement

Before the campaign starts, provide a small local evaluator that can:

1. reconstruct each model from its recorded command/config;
2. load the pretrained backbone and `best_acc.pt`;
3. infer validation and test probabilities;
4. save sample IDs with the arrays;
5. run the ensemble search without loading MRI volumes again when prediction
   artifacts are already available.

The evaluator must fail if class order, sample IDs, probability shape, or seed
coverage do not match. It must never fall back to test metrics to repair a
missing validation decision.

Implementation status: the pilot evaluator documented in Section 13 currently
handles validation inference and ensemble CV for the two seed-42 candidates
available locally. Full candidate reconstruction/search and the final test
inference workflow remain to be implemented.

## 13. Local seed-42 two-candidate pilot (2026-11-08)

### Scope and protocol

The first executable pilot covers only the two seed-42 checkpoints currently
available under `checkpoints/`:

1. DenseNet121 MoCo full fine-tuning, seed 42;
2. 3DINO + DenseBus weighted sum + DA-VPT `B2_c050`, seed 42.

Both are R1, five-class candidates. The pilot used GPU inference on an NVIDIA
RTX 4060 Laptop GPU with PyTorch `2.3.1+cu121`, BF16 autocast, evaluation batch
4, and two workers. It loaded validation only; test samples and labels were
not loaded or evaluated.

The validation set has 815 MRI volumes from 411 patient IDs. Repeated
stratified grouped 4-fold CV uses split seeds `42, 43, 44, 45, 46`, groups by
CSV `id`, and reuses the same cached model probabilities across all folds. The
metadata is stored in
`data/ensemble_cv/validation_grouped_stratified_4fold_repeats5_seed42-46.json`
(file SHA256 `74a79c92f9451ae2b972d9798d2de3099978978a237a76a95aa6ada4d5595b60`;
canonical-payload SHA256 `75b96f2c082d5fc301cfb81a93e5695a240c7b42c9f0a2d8fccbeb266a1a6a01`).

The pilot evaluates each candidate separately, hard voting, soft mean, soft
median, weighted soft voting, and L2 logistic stacking. With exactly two
candidates, coordinate-wise median probabilities equal the arithmetic mean.
Weighted soft weights and logistic parameters are fit on each fold's fit
portion and scored on its held-out patients. No candidate model is retrained.

### Repeated-CV results

Accuracy is the primary metric. The `±` values for weighted voting and
logistic stacking are sample standard deviations across five repeat-level
scores; fixed methods produce the same prediction over every fold repeat.

| Method | Accuracy | QWK | Macro F1 | Macro AUC |
|---|---:|---:|---:|---:|
| DenseNet alone | 68.59% | 0.8086 | 0.6312 | 0.9050 |
| 3DINO Ours alone | 66.01% | 0.8007 | 0.6173 | 0.8926 |
| Hard vote | 67.98% | 0.8083 | 0.6303 | 0.8069 |
| Soft mean | 67.73% | 0.8108 | 0.6289 | 0.9049 |
| Soft median | 67.73% | 0.8108 | 0.6289 | 0.9049 |
| Weighted soft | 68.47% ± 0.15 pp | 0.8093 ± 0.0007 | 0.6380 ± 0.0032 | 0.9059 ± 0.0003 |
| Logistic stacking | 65.47% ± 0.14 pp | 0.7788 ± 0.0015 | 0.5161 ± 0.0074 | 0.8957 ± 0.0028 |

The fit-fold weighted-soft solution assigned DenseNet a mean weight of `0.816`
(sample SD `0.058`, range `0.710–0.905` across 20 fold fits); 3DINO received
the remaining weight. In this two-model pilot, weighted voting did not exceed
DenseNet's standalone Accuracy. It slightly increased macro F1 and QWK, so the
result is a modest complementarity signal rather than evidence that the
ensemble is a stronger primary classifier. Logistic stacking was worse on
these held-out folds and should not be preferred from this pilot.

### Reproduction and interpretation caveat

DenseNet's local validation Accuracy matches its checkpoint's recorded
`best_val_acc` exactly (`68.59%`). The 3DINO checkpoint records `66.26%`
(540/815) in both `meta.json` and the checkpoint's saved validation metrics;
local batch-4 inference produced `66.01%` (538/815). The earlier local batch-1
pilot produced `66.13%` (539/815). The local 3DINO pretrained file hash matches
the project-pinned SHA256, and prediction IDs/labels match the CSV. The local
runtime reports that flash attention is unavailable and uses an SDPA fallback.
That is a plausible source of small BF16/kernel-dependent logit differences,
but the cause has not been proven. Treat this 3DINO pilot score as the output
of the recorded local inference environment; do not describe it as exact
reproduction of the training-time validation score.

These CV results are conditional on checkpoints whose `best_acc` selection
already used the same validation set. Grouped folds reduce overfitting in the
ensemble layer but do not undo candidate checkpoint selection on validation.
They are exploratory and do not replace the untouched test evaluation after
the candidate pool and ensemble recipe have been fixed.

### Artifacts

The implementation is `code/ensemble/run_local_two_candidate_ensemble.py`.
Fold metadata is in the `data/ensemble_cv/` path above. Batch-4 outputs are in
`output/local_ensemble_seed42_two_candidates_evalbs4/`, including candidate
probabilities, repeated-CV predictions, per-fold fit parameters, confusion
matrices, result CSV/JSON files, and a run manifest. The earlier batch-1 pilot
is preserved separately in
`output/local_ensemble_seed42_two_candidates/`.

The evaluator currently supports this two-candidate seed-42 pilot only; it is
not yet the full 5 Full-FT + 8 PEFT/Ours campaign evaluator described above.

## 14. Five-seed lightweight meta-learner extension (2026-11-08)

### Scope

The local extension uses the same two candidate families for seeds `42–46`:
DenseNet121 MoCo full fine-tuning and 3DINO DenseBus weighted sum + DA-VPT
`B2_c050`. All ten checkpoints are present and marked R1/five-class. The local
test split has 1,636 MRI volumes from 825 patient IDs and shares no patient ID
with validation.

The validation search compares the existing methods plus small, deliberately
low-capacity stackers over the concatenated ten candidate probabilities:

- Logistic Regression with L2, `C=0.1`;
- one-hidden-layer MLPs with 4 units/`alpha=1` and 8 units/`alpha=10`, using
  L-BFGS;
- Decision Tree with `max_depth=2`, `min_samples_leaf=20`;
- Random Forest and Extra Trees with 64 trees, `max_depth=3`, and
  `min_samples_leaf=10`;
- HistGradientBoosting with 40 iterations, learning rate `0.05`, maximum
  depth 2, at most 7 leaves, minimum leaf size 15, and L2 regularization 1.

All methods are evaluated with the same repeated patient-grouped stratified
4-fold partitions for each candidate seed. The seed-42 validation CV ranking
selects the Top 5 ensemble configurations by Accuracy, with QWK, macro AUC,
and macro F1 as tie breakers. All predeclared methods are then fitted/frozen
using the complete seed-42 validation predictions before test inference. The
same frozen recipe is applied to every model seed `42–46`; this keeps the
primary seed comparison fixed rather than refitting weights separately for
each seed. Soft median is retained in the result tables as an alias of soft
mean because the two are mathematically identical with exactly two candidates.

The test evaluation reports all predeclared methods for each of the five
seeds, plus the two standalone models. This is an explicitly requested
multiple-method evaluation: report every result, do not select a winner or
change a method based on test scores. The Top 5 designation remains based
only on validation CV. Across-seed error bars are the sample SD across five
model-training seeds; they are not patient-level confidence intervals.

### Automation and outputs

The campaign implementation is
`code/ensemble/run_local_two_candidate_5seed_meta.py`. Start it unattended in
a hidden process with
`code/ensemble/start_local_two_candidate_5seed_meta.ps1`. The launcher writes
its PID and stdout/stderr logs under
`output/local_ensemble_two_candidate_5seed_meta_20261108/`. The run manifest
is updated by phase and can resume cached candidate inference after an
interruption. No test inference starts until the validation ranking and frozen
recipes have been saved.

Expected final summaries are `validation_cv_summary_by_seed.csv`,
`validation_cv_summary_across_seeds.csv`, `top5_ensemble_configs.json`,
`test_metrics_by_seed.csv`, and `test_mean_sd_across_seeds.csv`. Full per-seed
confusion matrices, predictions, fit parameters, and classifier files are
saved alongside them. The full campaign evaluator remains specific to these
two candidate families; it does not yet process the complete 13-model pool.

### Initial shared-recipe evaluation (2026-11-08)

This was the first five-seed evaluation: each learned recipe was fitted from
seed-42 validation predictions and reused unchanged for seeds 42-46. It remains
a valid shared-recipe transfer analysis. The per-seed-refit evaluation in
Section 15 supersedes it as the primary result after the protocol clarification
on 2026-11-08.

The unattended campaign completed with status `complete`. It inferred all ten
candidate checkpoints on validation and test, evaluated all 13 predeclared
methods on all five seeds, and wrote prediction files and confusion matrices.
The five seeds refer to five independently trained candidate checkpoint
pairs. For the learned stackers and weighted vote, the fitted recipe is always
the one frozen from seed-42 validation; it is reused unchanged for seeds
43–46. The reported standard deviation is the **sample SD across those five
candidate seeds**, not a patient-level confidence interval.

The Top 5 were selected using seed-42 repeated grouped-CV Accuracy, with QWK,
macro AUC and macro F1 as tie breakers:

| Rank | Method | Seed-42 CV Accuracy |
|---:|---|---:|
| 1 | Weighted soft | 68.47% ± 0.15 pp |
| 2 | Hard vote | 67.98% |
| 3 | Soft mean | 67.73% |
| 4 | MLP, hidden size 4, L2 alpha 1 | 67.41% ± 0.62 pp |
| 5 | Extra Trees, 64 trees, depth 3, leaf size 10 | 66.63% ± 0.29 pp |

The seed-42 full-validation weighted-soft recipe assigns DenseNet weight
`0.816974` and 3DINO Ours weight `0.183026`. The complete ranking and frozen
MLP/tree objects are in `top5_ensemble_configs.json`,
`validation_seed42_method_ranking.json`, `frozen_ensemble_configs.json`, and
`frozen_ensemble_models/`.

All 13 methods were evaluated on test for every seed, as requested. The table
below reports Accuracy, QWK, macro F1 and macro AUC as mean ± sample SD across
seeds `42–46`. All four metrics are shown as percentages rounded to two decimal
places; SD is shown in percentage points (pp). Test results are descriptive;
they were not used to change the Top 5, weights, or any method setting. The
machine-readable full-precision values remain in `test_mean_sd_across_seeds.csv`;
the rounded display table is also available as
`test_mean_sd_across_seeds_display.csv`.

| Method | Param | Accuracy (%) | QWK (%) | Macro F1 (%) | Macro AUC (%) |
|---|---|---:|---:|---:|---:|
| DenseNet alone | Standalone DenseNet prediction; no ensemble fit | 66.97 ± 0.57 pp | 82.59 ± 0.62 pp | 60.80 ± 1.50 pp | 89.56 ± 0.37 pp |
| 3DINO Ours alone | Standalone 3DINO Ours prediction; no ensemble fit | 67.15 ± 0.57 pp | 81.74 ± 0.40 pp | 61.56 ± 0.99 pp | 89.22 ± 0.33 pp |
| Hard vote | 2 candidates; equal hard vote | 67.80 ± 0.45 pp | 82.70 ± 0.64 pp | 61.21 ± 0.53 pp | 80.19 ± 0.64 pp |
| Soft mean | 2 candidates; probability weights 0.5 / 0.5 | 67.74 ± 0.47 pp | 82.80 ± 0.60 pp | 61.46 ± 0.58 pp | 89.99 ± 0.36 pp |
| Soft median | Coordinate-wise median of 2 probability vectors | 67.74 ± 0.47 pp | 82.80 ± 0.60 pp | 61.46 ± 0.58 pp | 89.99 ± 0.36 pp |
| Weighted soft | DenseNet 0.81697; 3DINO Ours 0.18303; fitted on seed-42 validation | 67.51 ± 0.71 pp | 82.79 ± 0.67 pp | 61.46 ± 1.37 pp | 89.83 ± 0.35 pp |
| Logistic stacking | C=0.1; L2; lbfgs; max_iter=2000 | 67.15 ± 0.38 pp | 80.90 ± 0.47 pp | 54.29 ± 1.34 pp | 89.98 ± 0.30 pp |
| MLP, hidden size 4, L2 alpha 1 | hidden=(4,); ReLU; lbfgs; alpha=1; max_iter=500 | 68.06 ± 0.28 pp | 82.14 ± 0.34 pp | 58.82 ± 1.10 pp | 90.04 ± 0.20 pp |
| MLP, hidden size 8, L2 alpha 10 | hidden=(8,); ReLU; lbfgs; alpha=10; max_iter=500 | 67.57 ± 0.57 pp | 81.35 ± 0.58 pp | 56.50 ± 1.93 pp | 90.02 ± 0.27 pp |
| Decision Tree, depth 2, leaf size 20 | Gini; max_depth=2; min_samples_leaf=20 | 65.81 ± 0.51 pp | 80.05 ± 0.63 pp | 43.07 ± 0.63 pp | 84.65 ± 0.44 pp |
| Random Forest, 64 trees, depth 3, leaf size 10 | 64 trees; max_depth=3; min_samples_leaf=10; max_features=1.0 | 67.40 ± 0.40 pp | 82.84 ± 0.45 pp | 61.39 ± 0.72 pp | 89.68 ± 0.23 pp |
| Extra Trees, 64 trees, depth 3, leaf size 10 | 64 trees; max_depth=3; min_samples_leaf=10; max_features=1.0 | 67.84 ± 0.32 pp | 81.89 ± 0.44 pp | 58.00 ± 1.10 pp | 89.92 ± 0.27 pp |
| HistGradientBoosting, 40 iterations, depth 2 | log_loss; lr=0.05; max_iter=40; max_depth=2; max_leaf_nodes=7; min_samples_leaf=15; L2=1; early_stopping=False | 67.67 ± 0.52 pp | 82.62 ± 0.35 pp | 61.81 ± 0.76 pp | 89.75 ± 0.30 pp |

In this run, the four-unit MLP has the highest observed test Accuracy among
these methods (`68.06% ± 0.28 pp`), while the validation-selected Top 5 also
contains it at rank 4. This is a report of the completed, predeclared test
evaluation, not a new test-based selection rule. The two-candidate ensemble
does not establish that the meta-learners outperform the strongest component
consistently: the MLP's seed-42 validation-CV Accuracy is `67.41%`, below
DenseNet's `68.59%` standalone score; its advantage is its higher observed
five-seed test mean and smaller across-seed SD in this particular evaluation.
The small validation set, checkpoint selection on validation, and the fact
that many methods were reported should remain explicit in any interpretation.

Soft median exactly matches soft mean because there are only two probability
vectors. Hard voting's AUC is based on one-hot vote probabilities and is not
directly comparable to probability-based AUCs. Weighted soft uses one weight
vector fitted on the complete seed-42 validation set; its test mean being
below both components' test means does not alter that frozen recipe.

The all-seed grouped-CV summaries are in
`validation_cv_summary_by_seed.csv` and
`validation_cv_summary_across_seeds.csv`. Test metrics by seed are in
`test_metrics_by_seed.csv`; mean/SD summaries are in
`test_mean_sd_across_seeds.csv`. The run manifest records all ten checkpoint
and metadata hashes and confirms `test_results_used_for_selection: false`.
There are 65 test prediction artifacts and 65 test confusion-matrix images
(13 methods × 5 seeds), plus the ten cached candidate probability files.

DenseNet validation inference matched the recorded checkpoint Accuracy for
all five seeds. Local 3DINO inference differed from the recorded validation
Accuracy by at most two cases out of 815 (`0.245` percentage points). The
RTX 4060 runtime used SDPA fallback because flash attention was unavailable.
The 3DINO inference differences are therefore retained as a numerical/runtime
caveat; candidate IDs, labels, R1 preprocessing and pinned pretrained hash
were verified.

## 15. Per-seed refit correction and results (2026-11-08)

### Fixed choices and refit procedure

The method list, all method hyperparameters, the candidate pair, and the Top-5
shortlist remain unchanged from the initial campaign. The Top 5 is still chosen
only from repeated grouped-CV on seed-42 validation predictions, in this order:
weighted soft, hard vote, soft mean, four-unit MLP, and Extra Trees.

For each model seed 42-46, every learned recipe was refitted using the full 815
validation predictions from that same seed's DenseNet/3DINO pair. Its matching
DenseNet and 3DINO candidate predictions on test were then passed through the refitted
recipe. Thus the method and hyperparameters are fixed across seeds, while
learned parameters such as weighted-soft coefficients and meta-learner trees
or MLP weights are fitted separately per seed. Fixed methods (standalone,
hard vote, soft mean, and soft median) require no fitting. The five candidate
seeds were not pooled as if they were distinct patients.

The component checkpoints were previously selected using validation metrics,
so this analysis remains conditional on those checkpoint choices. The held-out
test set was not used to fit the ensemble recipes or choose methods.

The ten candidate validation/test probability caches from the initial
GPU-inference campaign were reused and provenance-checked against the source
manifest, CSV, sample IDs, labels, and checkpoint metadata hashes. No candidate
model was retrained or re-inferred in this correction. The sklearn refits ran
on CPU. Test labels were used only to compute the predeclared final metrics;
they did not change the method list, Top 5, weights, or hyperparameters.

### Weighted-soft weights fitted on each validation seed

| Model seed | DenseNet weight | 3DINO Ours weight |
|---:|---:|---:|
| 42 | 0.816974 | 0.183026 |
| 43 | 0.764286 | 0.235714 |
| 44 | 0.746585 | 0.253415 |
| 45 | 0.830718 | 0.169282 |
| 46 | 0.743034 | 0.256966 |

The `0.816974 / 0.183026` pair previously reported is specifically the seed-42
fit. It is not a single weight vector for all five seeds under this corrected
analysis.

### Test metrics

Each cell is mean +/- sample SD across the five matched candidate seeds. Values
are percentages; SD is in percentage points. The SD describes variation across
model seeds, not a patient-level confidence interval.

| Method | Accuracy (%) | QWK (%) | Macro F1 (%) | Macro AUC (%) |
|---|---:|---:|---:|---:|
| DenseNet alone | 66.97 +/- 0.57 | 82.59 +/- 0.62 | 60.80 +/- 1.50 | 89.56 +/- 0.37 |
| 3DINO Ours alone | 67.15 +/- 0.57 | 81.74 +/- 0.40 | 61.56 +/- 0.99 | 89.22 +/- 0.33 |
| Hard vote | 67.80 +/- 0.45 | 82.70 +/- 0.64 | 61.21 +/- 0.53 | 80.19 +/- 0.64 |
| Soft mean | 67.74 +/- 0.47 | 82.80 +/- 0.60 | 61.46 +/- 0.58 | 89.99 +/- 0.36 |
| Soft median | 67.74 +/- 0.47 | 82.80 +/- 0.60 | 61.46 +/- 0.58 | 89.99 +/- 0.36 |
| Weighted soft, refit per seed | 67.49 +/- 0.67 | 82.71 +/- 0.71 | 61.43 +/- 1.30 | 89.87 +/- 0.34 |
| Logistic stacking | 67.26 +/- 0.28 | 81.15 +/- 0.35 | 54.87 +/- 1.03 | 90.09 +/- 0.21 |
| MLP, hidden size 4, alpha 1 | 68.07 +/- 0.24 | 82.31 +/- 0.45 | 58.79 +/- 0.76 | 90.09 +/- 0.22 |
| MLP, hidden size 8, alpha 10 | 67.54 +/- 0.45 | 81.50 +/- 0.53 | 56.94 +/- 1.19 | 90.12 +/- 0.22 |
| Decision Tree, depth 2, leaf size 20 | 65.21 +/- 1.15 | 79.52 +/- 0.91 | 42.40 +/- 1.44 | 84.10 +/- 0.86 |
| Random Forest, 64 trees, depth 3, leaf size 10 | 66.86 +/- 0.84 | 82.48 +/- 0.60 | 61.04 +/- 2.02 | 89.48 +/- 0.21 |
| Extra Trees, 64 trees, depth 3, leaf size 10 | 67.68 +/- 0.46 | 81.83 +/- 0.63 | 57.80 +/- 1.35 | 89.95 +/- 0.25 |
| HistGradientBoosting, 40 iterations, depth 2 | 67.51 +/- 0.44 | 82.90 +/- 0.39 | 62.17 +/- 0.90 | 89.86 +/- 0.22 |

The four-unit MLP remains the highest-Accuracy method in this predeclared
evaluation at 68.07% +/- 0.24 pp; it was already in the validation-selected Top
5 at rank 4. This is not a test-based method selection. Weighted soft has a
lower Accuracy mean than soft mean here, despite fitting its weight separately
on each seed's validation predictions. The fit and held-out test scores should
not be conflated: the weights minimize validation NLL, not test error.

### Reproduction artifacts

The runner is `code/ensemble/rerun_two_candidate_5seed_per_seed_refit.py`.
Outputs are under
`output/local_ensemble_two_candidate_5seed_meta_per_seed_refit_20261108/`.
The key files are `weighted_soft_weights_by_seed.csv`,
`validation_fitted_recipes_by_seed.json`, `test_metrics_by_seed.csv`, and
`test_mean_sd_across_seeds.csv`. It contains 65 per-method test prediction
files and 65 confusion matrices (13 methods x 5 seeds). The original
shared-recipe results and their artifacts remain in
`output/local_ensemble_two_candidate_5seed_meta_20261108/` for a separate
comparison.

## 16. Post-hoc weighted soft per class (2026-11-08)

### Definition and fitting

This additional method keeps the same two candidates and assigns one DenseNet
mixing weight per KL class. For image `i` and class `k`:

```text
q[i,k] = w[k] * p_dense[i,k] + (1 - w[k]) * p_ours[i,k]
p_ensemble[i,k] = q[i,k] / sum_j q[i,j]
```

The five weights are bounded to `[0, 1]` and fitted by minimizing validation
negative log-likelihood. The fitting is repeated inside the existing patient-
grouped, stratified 4-fold CV (five repeats), separately for each candidate
model seed. Final weights are refit on all 815 validation volumes for each
matching seed pair, then evaluated on its cached test probabilities. The
optimization uses CPU-only SciPy L-BFGS-B with an analytic float64 gradient
and eight deterministic starting points, including the corresponding scalar
weighted-soft solution. The single scalar weight is therefore a nested
feasible solution of this per-class parameterization.

The seed-42-selected Top 5 and all method hyperparameters remain unchanged.
This post-hoc method is reported as an additional exploratory result and is
not inserted into the Top 5: the earlier methods' test results had already
been inspected before this method was proposed. Do not use its test score to
claim confirmatory improvement or revise a selection made from validation.

### Validation and fitted weights

Repeated grouped-CV Accuracy is mean +/- sample SD over the five fold repeats
for each candidate seed:

| Candidate seed | Validation Accuracy (%) |
|---:|---:|
| 42 | 68.12 +/- 0.37 |
| 43 | 67.78 +/- 0.37 |
| 44 | 68.88 +/- 0.19 |
| 45 | 68.61 +/- 0.16 |
| 46 | 68.83 +/- 0.45 |

Full-validation DenseNet weights were:

| Seed | KL0 | KL1 | KL2 | KL3 | KL4 |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.863222 | 1.000000 | 0.851169 | 0.369144 | 0.691889 |
| 43 | 1.000000 | 0.897136 | 0.607055 | 0.302718 | 1.000000 |
| 44 | 0.893107 | 1.000000 | 0.743008 | 0.088110 | 1.000000 |
| 45 | 1.000000 | 0.994375 | 0.748065 | 0.489076 | 0.528772 |
| 46 | 0.932589 | 0.556377 | 0.645783 | 0.521547 | 1.000000 |

The 3DINO Ours weight for each class is `1 - w[k]`. Several weights hit the
boundary. Since there are only 27 KL4 validation volumes, the class-specific
fit has a clear overfitting risk; grouped CV is included as a validation-only
diagnostic, but the test estimate is still exploratory.

### Test results and caveats

| Candidate seed | Accuracy (%) | QWK (%) | Macro F1 (%) | Macro AUC (%) |
|---:|---:|---:|---:|---:|
| 42 | 67.24 | 82.40 | 60.75 | 89.76 |
| 43 | 67.42 | 81.72 | 59.69 | 89.40 |
| 44 | 67.91 | 83.05 | 62.56 | 89.87 |
| 45 | 68.15 | 83.42 | 62.24 | 90.19 |
| 46 | 67.05 | 83.23 | 62.20 | 90.12 |
| **Mean +/- sample SD** | **67.56 +/- 0.46** | **82.77 +/- 0.70** | **61.49 +/- 1.23** | **89.87 +/- 0.31** |

Compared with scalar weighted soft refit per seed, the Accuracy mean changes
from `67.49 +/- 0.67%` to `67.56 +/- 0.46%`; this small difference is
descriptive and not evidence of a reliable gain. Test labels were not used to
fit the per-class weights. However, because the new method was conceived after
reviewing earlier test results, report it as post-hoc exploratory analysis.

The first implementation, in
`output/local_ensemble_weighted_soft_per_class_20261108/`, is marked invalid:
float32 normalization inside the objective erased finite-difference optimizer
changes, leaving all five weights equal to scalar weighted soft. The corrected
CPU run is `output/local_ensemble_weighted_soft_per_class_20261108_v2/`; its
runner is `code/ensemble/run_weighted_soft_per_class.py`. It contains repeated
CV predictions and fold weights, five full-validation weight vectors, test
predictions, confusion matrices, and mean/SD metrics. No candidate checkpoint
was retrained or re-inferred.

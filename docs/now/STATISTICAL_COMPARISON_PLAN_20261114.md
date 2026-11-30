# Statistical comparison plan for single models and ensembles

Date: 2026-11-20  
Status: per-seed and five-seed hierarchical analyses completed from cached
test predictions, including two 3DINO ablation contrasts. Results are
exploratory: the selected representatives were nominated after test-evaluated
outputs were available. Requested scan-level McNemar/DeLong tests do not
account for knees clustered within a patient; patient-cluster bootstrap
results are reported for dependence-aware inference.

## 1. What Hùng is proposing

Hùng wants the journal to answer whether observed differences between EViKO
(`Ours`) and the strongest relevant alternatives are larger than would
reasonably be expected from test-sample variation.

The proposal has two layers:

1. **Single-model benchmark:** choose one Full Fine-Tuning (FFT)
representative and one PEFT representative, then compare the selected Ours
model with each representative on the same test cases.
2. **Ensemble benchmark:** compare the best validation-selected combinations
that contain Ours with the corresponding combinations that do not contain
Ours. This tests whether Ours adds useful predictive information to an
ensemble.

For each predeclared pair, the requested endpoints and methods are:

| Endpoint | Requested method | What is paired |
|---|---|---|
| AUC | DeLong test | The two models' probability scores on the same cases |
| Accuracy | McNemar test | Whether each model is correct or incorrect on each same case |
| Quadratic weighted kappa (QWK) | Paired bootstrap, 1,000 resamples | The two models' predictions and labels resampled together |

Apply Holm correction to the predeclared family of p-values. Report effect
sizes and uncertainty intervals alongside p-values; a corrected p-value alone
does not describe the size or practical value of a difference.

## 2. Planned comparisons

### 2.1 Single-model representatives

Select one representative configuration from each eligible family using
validation evidence and the declared checkpoint rule. The initial contrasts
are:

| Contrast | Pair |
|---|---|
| S1 | Best Ours vs best comparable FFT representative |
| S2 | Best Ours vs best comparable PEFT representative |
| S3 | Ours (3DINO DenseBus weighted sum + DA-VPT) vs 3DINO DenseBus weighted sum |
| S4 | Ours (3DINO DenseBus weighted sum + DA-VPT) vs 3DINO DA-VPT B2_c050 |

“Best” must be resolved before inspecting the test scores used for these
contrasts. For a model with multiple training seeds, first define whether the
representative means a configuration evaluated at a fixed seed or the
configuration represented by its complete seed set. Do not choose an individual
seed by its test score.

“Comparable” also needs a short written definition: same held-out cases,
five-grade task, compatible R1 preprocessing and the checkpoint-selection rule
used by the study. Report parameter count and pretraining source so that the
comparison does not imply equal capacity or equal pretraining when those differ.

### 2.2 Ensemble contrasts

Select each recipe from validation predictions only, freeze its model members
and ensemble rule, and compare the paired predictions on test:

| Contrast | Pair | Question |
|---|---|---|
| E1 | Best PEFT ensemble **with Ours** vs best PEFT ensemble **without Ours** | Does Ours add value to a PEFT combination? |
| E2 | Best hybrid ensemble **with Ours** vs best hybrid ensemble **without Ours** | Does Ours add value to the broader hybrid combination? |
| E3 | Best hybrid ensemble **with Ours** vs best FFT-only ensemble | Does the Ours-containing hybrid improve over the FFT ensemble reference? |

The source ensemble protocol defines the candidate pools and validation-only
selection process. Use its frozen recipe and matched-seed rules; do not define
“best ensemble” by test Accuracy, test QWK or test AUC. Record the exact member
models, seeds, weights or fitted meta-learner, and the validation selection
artifact for both sides of every contrast.

### 2.3 Ensemble versus single-model contrasts

Add direct comparisons of each unique selected Ours-containing ensemble with
(a) the Ours single model and (b) the strongest standalone model among that
ensemble's members. Select the strongest member by mean validation Accuracy
over the matched five seeds, then freeze that identity before examining its
test comparison. If named ensemble contrasts reuse the exact same ensemble
configuration, count the ensemble-versus-single hypotheses only once; do not
inflate the Holm family with duplicate tests.

## 3. Pairing and data integrity

These are paired tests because both methods predict the same held-out cases.
Before any test is calculated, create one audit table that proves, for every
contrast:

- the case IDs and true labels are identical and in the same order;
- both prediction files use the same five-class order `KL0` through `KL4`;
- probability arrays are finite, nonnegative, and sum to one within the
  declared numeric tolerance;
- predictions are the argmax of the probabilities, unless the saved model
  applies a separately declared decision rule;
- each selected checkpoint and ensemble recipe was selected without test
  metrics;
- each model has exactly one prediction per test case.

Use sample IDs to align records; never assume that equal row positions imply
equal cases. Preserve the aligned labels, probabilities and predictions used
for each contrast, together with source hashes and a machine-readable manifest.

The statistical unit must also be audited. If a patient can contribute both
knees or multiple MRI volumes, those rows are clustered observations rather
than independent patients. Ordinary DeLong and McNemar tests assume independent
units. In that situation, do not report their ordinary p-values as if all
volumes were independent: use a cluster-aware method or define one independent
unit per patient before inference. The QWK bootstrap must resample whole
patient clusters, keeping all rows from a sampled patient together.

## 4. Test details and reporting

### 4.1 Accuracy: paired McNemar

For each case, compare whether A and B are correct. Let `b` be cases where A is
correct and B is wrong, and `c` cases where A is wrong and B is correct. The
McNemar test uses these discordant pairs; cases both methods get right or both
get wrong do not determine the test statistic.

Use a two-sided exact McNemar test unless the analysis implementation records a
predeclared reason to use another variant. Report `b`, `c`, the observed
Accuracy difference in percentage points, its paired interval, raw p-value and
Holm-adjusted p-value. The direction of the difference must be defined in the
contrast manifest, for example `Ours minus comparator`.

McNemar tests equality of correctness rates (difference zero). If the journal
claim is specifically that Ours improves Accuracy by **more than 1 percentage
point**, that is a different hypothesis: the lower confidence bound for the
Accuracy difference must exceed `+1 pp`, or a predeclared one-sided test must
test the `+1 pp` margin. A significant difference from zero does not by itself
prove a gain greater than one point.

### 4.2 AUC: paired DeLong and the five-class issue

DeLong is a paired comparison of correlated ROC AUCs. Use each model's
probability scores, not just its hard predictions. The standard DeLong test is
for a binary ROC AUC. For this five-grade task, the direct, auditable use is
one-vs-rest DeLong for each KL grade, with the five class-specific tests
reported and Holm-corrected within the declared AUC family.

Do not describe five one-vs-rest DeLong tests as one DeLong test of macro AUC.
If the paper's inferential claim is specifically about **macro AUC**, use a
paired patient/cluster bootstrap for the macro-AUC difference, or implement and
document a validated generalized test for the macro-AUC statistic. The
class-wise DeLong results can still be reported to show which grades drive the
difference. Confirm the intended AUC summary before coding the final test
runner.

### 4.3 QWK: paired bootstrap

For each replicate, sample the independent test units with replacement and
calculate:

```text
delta_qwk = QWK(Ours) - QWK(comparator)
```

Keep labels and both methods' predictions together during resampling. Use
1,000 paired resamples as requested, record the bootstrap RNG seed, and report
the observed QWK difference and a 95% paired bootstrap interval. If cases are
clustered by patient, sample patients and retain all their cases per draw.

Holm correction requires p-values. The implementation must therefore define
and record the bootstrap p-value method before producing final results. A
reproducible default is a two-sided, null-centered bootstrap: for each
replicate calculate `e_b = delta_qwk_b - delta_qwk_observed`, then

```text
p = (1 + count(|e_b| >= |delta_qwk_observed|)) / (B + 1)
```

With `B=1,000`, the smallest attainable p-value is approximately `0.001`;
this may be too coarse for stringent Holm thresholds. Use at least 10,000
resamples for the final journal analysis if the corrected conclusion is near a
decision boundary, while retaining 1,000 as the requested initial analysis.

## 5. Multiplicity and decision rule

Freeze the contrast list before opening the paired test results. The proposed
confirmatory correction family is all predeclared contrasts and inferential
endpoints together: S1–S4, E1–E3 and ES1–ES4, across Accuracy, QWK and the declared AUC
test. Apply the Holm step-down procedure to these raw p-values at family-wise
`alpha=0.05`. If class-wise DeLong results are included, include the planned
class-level AUC hypotheses in the AUC family and state this explicitly.

This all-claims family is conservative and prevents selecting whichever
metric/contrast happens to look significant. If the journal instead treats
Accuracy as the sole primary endpoint and AUC/QWK as secondary endpoints, state
that hierarchy before analysis and define a separate correction plan; do not
choose the correction scope after seeing p-values.

For every contrast and endpoint, report:

- both methods' point estimates and `Ours − comparator` effect size;
- the relevant paired uncertainty interval;
- raw p-value and Holm-adjusted p-value;
- significance at the predeclared alpha, without treating significance as
  evidence of practical importance;
- prediction source, checkpoint/ensemble provenance and sample count.

## 6. Important validity limitation: repeated use of the test set

The repository already contains exploratory test-based model comparisons and
selection decisions, including legacy checkpoints whose representative status
was influenced by test results. Holm corrects multiplicity among the tests
included in its family; it does **not** correct selection of a “best” model or
ensemble after looking at those same test results. Re-running a p-value on the
same held-out test set does not make a post-hoc winner confirmatory.

Before calling the journal results confirmatory, audit the provenance of every
representative and ensemble choice. If any choice was based on the target test
metrics, label the statistical analysis exploratory and obtain an untouched
external cohort or a new predeclared test set for confirmatory claims. Do not
hide this limitation by applying Holm correction.

The existing `docs/now/3DINO_DECISION4_ANALYSIS.md` already reports paired
McNemar and paired bootstrap comparisons for selected 3DINO contrasts. Treat
those numbers as historical exploratory evidence under their documented
checkpoint/test-selection caveats; do not silently combine them with the new
family-wise analysis.

## 7. Multi-seed interpretation

Patient-level paired tests answer whether two fixed prediction systems differ
on the sampled test cases. They do not measure variation from model training
seeds. Conversely, mean ± sample SD across five seeds describes training-run
variation but is not a patient-level significance test.

For a representative architecture with several seeds, report the per-seed
metrics and the mean ± sample SD separately. Do not stack `5 × N` predictions
and treat them as `5N` independent patients. If the intended journal claim is
about expected performance over training randomness, predeclare a hierarchical
paired analysis that accounts for both patient clusters and matched training
seeds; that is a separate estimand from testing one fixed seed-42 checkpoint.

## 8. Workflow status and remaining work

The exploratory analyses in Section 10 have completed prediction alignment,
source hashing, per-seed paired McNemar/DeLong tests, patient-cluster bootstrap,
the five-seed hierarchical bootstrap, Holm corrections and machine-readable
reporting. Representative and ensemble selection was not validation-only, so
these results do not meet the confirmatory workflow below.

For a journal-grade confirmatory analysis:

1. Freeze the candidate lists and comparisons before opening a new, untouched
   test cohort.
2. Select representatives and ensemble recipes using validation data only;
   record run IDs, checkpoint hashes, seeds, ensemble members and the complete
   selection rule in a manifest.
3. Audit test-use history and mark each contrast `confirmatory` or
   `exploratory`.
4. Align test IDs, labels, probabilities and predictions; define the patient
   as the independent sampling unit or use a patient-cluster-aware paired test.
5. Lock the AUC estimand, bootstrap p-value method, resample count and Holm
   family before calculating the confirmatory results.
6. Run the analysis runner and review effect sizes, adjusted p-values,
   confidence intervals and provenance before making journal claims.

### Inputs the analysis runner must consume

- a contrast manifest with comparison ID, family, side A/B, prediction paths,
  seeds, hashes, validation selection evidence and inferential status;
- test sample IDs, patient/group IDs, labels and `[N,5]` probabilities for
  each side;
- a fixed class order and metric implementation/version;
- bootstrap count and RNG seed;
- the Holm family membership and alpha.

### Required outputs

- one row per contrast and endpoint with raw/adjusted p-values and effect size;
- class-wise ROC AUC/DeLong output and the declared macro-AUC inference;
- McNemar discordant counts;
- paired QWK bootstrap distribution summary and interval;
- an alignment/provenance audit, full analysis manifest and report;
- a clear `confirmatory` or `exploratory` label on every conclusion.

## 9. Source documents

- `docs/now/ENSEMBLE_FULLFT_PEFT_OURS_PROTOCOL_20261107.md` — ensemble
  candidate pools, validation-only selection, fixed recipes and matched seeds.
- `docs/now/3DINO_DECISION4_ANALYSIS.md` — existing one-seed paired
  McNemar/bootstrap example and its interpretation limits.
- `docs/now/HUNGPH_LIVE_RESULTS_20GB.md` — current 20GB run/result inventory.
- `code/baselines/common/metrics.py` and `code/baselines/common/viz.py` —
  metric and prediction artifact conventions.

## 10. Expanded calculation from cached predictions (updated 2026-11-20)

No model was retrained and no checkpoint inference was run. The analysis used
the cached single-model predictions under
`output/local_ensemble_full_12_candidate_reduced_cpu_20261111/candidate_predictions/`
and reconstructed the selected ensemble scores from the cached member
probabilities. The archived ensemble hard-prediction matrix contains 1,525
rows (305 configurations × seeds 42–46) by 1,636 test scans.

### 10.1 Selected contrasts and exact ensemble configurations

| ID | Side A | Side B | Ensemble configuration IDs (A / B) |
|---|---|---|---|
| S1 | 3DINO DenseBus weighted sum + DA-VPT single, seeds 42-46 | DenseNet MoCo full FT, seeds 42-46 | n/a |
| S2 | 3DINO DenseBus weighted sum + DA-VPT single, seeds 42-46 | 3DINO Adaptformer, seeds 42-46 | n/a |
| S3 | Ours: 3DINO DenseBus weighted sum + DA-VPT, seeds 42-46 | 3DINO DenseBus weighted sum, seeds 42-46 | n/a |
| S4 | Ours: 3DINO DenseBus weighted sum + DA-VPT, seeds 42-46 | 3DINO DA-VPT B2_c050 candidate, seeds 42-46 | n/a |
| E1 | PEFT with Ours, hard vote | PEFT without Ours, hard vote | `212bcf613dbcba7a` / `b88ba711ea93eb34` |
| E2 | Hybrid with Ours, soft mean | Hybrid without Ours, validation-fitted weighted soft | `adb4472b9a57b1bb` / `b327935f70209d12` |
| E3 | Hybrid with Ours, soft mean | FFT DenseNet x ResNet, soft mean | `adb4472b9a57b1bb` / `ff850b775d88508c` |
| ES1 | PEFT with Ours hard vote | Ours single | `212bcf613dbcba7a` / single |
| ES2 | PEFT with Ours hard vote | Adaptformer single (validation winner) | `212bcf613dbcba7a` / single |
| ES3 | Hybrid with Ours soft mean | Ours single | `adb4472b9a57b1bb` / single |
| ES4 | Hybrid with Ours soft mean | DenseNet MoCo single (validation winner) | `adb4472b9a57b1bb` / single |

The exact member lists, validation ranks and per-seed weighted-soft recipes are
in `output/local_ensemble_full_12_candidate_reduced_cpu_20261111/paired_statistics_20261120_ours_3dino_ablation/analysis_manifest.json`
and `weighted_soft_recipes_by_seed.json` in the same output directory. The weighted-soft weights are fitted
on validation probabilities separately for each seed. Each reconstructed
ensemble argmax matched its archived hard prediction for every selected
configuration and seed (25 of 25 checks).


### 10.2 Data and prediction audit

- All selected comparisons have aligned test sample IDs, patient IDs, labels
  and class order `KL0`–`KL4`; each selected model supplies one prediction per
  scan. Probability arrays were checked for finite, nonnegative values that
  sum to one, and saved single-model predictions were checked against their
  probability argmax.
- Test size is 1,636 scans from 825 patients. The cluster-size distribution is
  811 patients with two knees and 14 with one knee. Class counts are KL0 636,
  KL1 296, KL2 440, KL3 214 and KL4 50.
- The five seeds are analyzed separately. The reported mean and sample SD below
  describe variation across those five seeds; they are not the p-value test.
- McNemar and DeLong use scan-level pairs and therefore treat 1,636 rows as
  independent. Since two knees from most patients are correlated, those
  p-values are nominal. Paired patient-cluster bootstrap p-values and 95% CIs
  are also calculated for Accuracy and each class-wise AUC; QWK uses the same
  patient-cluster resampling. The cluster bootstrap is the primary
  dependence-aware screen, though the test-set selection caveat still makes all
  results exploratory.

### 10.3 Per-seed performance and five-seed summaries

All metric values are percentages. Each seed row reports one trained model (or the corresponding ensemble built from that seed's members). The `Mean ± SD` row reports the arithmetic mean and sample standard deviation across the five seed-specific metric values; for each Δ column, it reports the mean and sample SD of the five paired differences. This is useful descriptive reporting and does not create a statistical test of an averaged model. The Single and Ensemble results are separated below.

#### Single-model comparisons

| Contrast | Seed | Acc A (%) | Acc B (%) | Delta Acc (pp) | QWK A (%) | QWK B (%) | Delta QWK (pp) | Macro AUC A (%) | Macro AUC B (%) | Delta Macro AUC (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 Ours vs DenseNet MoCo full FT | 42 | 67.54 | 66.38 | +1.16 | 81.97 | 82.23 | -0.26 | 89.47 | 89.48 | -0.01 |
| S1 Ours vs DenseNet MoCo full FT | 43 | 66.38 | 66.93 | -0.55 | 81.27 | 81.68 | -0.41 | 88.73 | 89.06 | -0.33 |
| S1 Ours vs DenseNet MoCo full FT | 44 | 67.73 | 67.24 | +0.49 | 82.26 | 82.87 | -0.62 | 89.52 | 89.56 | -0.05 |
| S1 Ours vs DenseNet MoCo full FT | 45 | 67.36 | 67.79 | -0.43 | 81.46 | 83.14 | -1.68 | 89.34 | 90.08 | -0.74 |
| S1 Ours vs DenseNet MoCo full FT | 46 | 66.75 | 66.50 | +0.24 | 81.73 | 83.04 | -1.31 | 89.05 | 89.63 | -0.58 |
| **S1 Ours vs DenseNet MoCo full FT** | **Mean +/- SD** | 67.15 +/- 0.57 | 66.97 +/- 0.57 | 0.18 +/- 0.70 | 81.74 +/- 0.40 | 82.59 +/- 0.62 | -0.86 +/- 0.61 | 89.22 +/- 0.33 | 89.56 +/- 0.37 | -0.34 +/- 0.32 |
| S2 Ours vs 3DINO Adaptformer | 42 | 67.54 | 66.32 | +1.22 | 81.97 | 80.74 | +1.23 | 89.47 | 88.95 | +0.51 |
| S2 Ours vs 3DINO Adaptformer | 43 | 66.38 | 66.44 | -0.06 | 81.27 | 80.95 | +0.32 | 88.73 | 89.44 | -0.71 |
| S2 Ours vs 3DINO Adaptformer | 44 | 67.73 | 66.08 | +1.65 | 82.26 | 80.04 | +2.22 | 89.52 | 89.32 | +0.20 |
| S2 Ours vs 3DINO Adaptformer | 45 | 67.36 | 65.77 | +1.59 | 81.46 | 81.89 | -0.43 | 89.34 | 88.84 | +0.50 |
| S2 Ours vs 3DINO Adaptformer | 46 | 66.75 | 65.89 | +0.86 | 81.73 | 80.85 | +0.88 | 89.05 | 88.72 | +0.32 |
| **S2 Ours vs 3DINO Adaptformer** | **Mean +/- SD** | 67.15 +/- 0.57 | 66.10 +/- 0.28 | 1.05 +/- 0.70 | 81.74 +/- 0.40 | 80.89 +/- 0.66 | 0.84 +/- 0.99 | 89.22 +/- 0.33 | 89.05 +/- 0.31 | 0.17 +/- 0.50 |
| S3 Ours vs 3DINO DenseBus weighted sum | 42 | 67.54 | 65.95 | +1.59 | 81.97 | 81.26 | +0.71 | 89.47 | 89.26 | +0.20 |
| S3 Ours vs 3DINO DenseBus weighted sum | 43 | 66.38 | 65.22 | +1.16 | 81.27 | 79.93 | +1.34 | 88.73 | 88.85 | -0.12 |
| S3 Ours vs 3DINO DenseBus weighted sum | 44 | 67.73 | 66.63 | +1.10 | 82.26 | 82.35 | -0.10 | 89.52 | 89.52 | -0.01 |
| S3 Ours vs 3DINO DenseBus weighted sum | 45 | 67.36 | 67.11 | +0.24 | 81.46 | 81.54 | -0.08 | 89.34 | 89.50 | -0.16 |
| S3 Ours vs 3DINO DenseBus weighted sum | 46 | 66.75 | 66.26 | +0.49 | 81.73 | 80.96 | +0.77 | 89.05 | 88.85 | +0.20 |
| **S3 Ours vs 3DINO DenseBus weighted sum** | **Mean +/- SD** | 67.15 +/- 0.57 | 66.23 +/- 0.71 | 0.92 +/- 0.54 | 81.74 +/- 0.40 | 81.21 +/- 0.88 | 0.53 +/- 0.61 | 89.22 +/- 0.33 | 89.20 +/- 0.33 | 0.02 +/- 0.17 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 42 | 67.54 | 59.66 | +7.89 | 81.97 | 72.77 | +9.20 | 89.47 | 85.35 | +4.12 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 43 | 66.38 | 61.55 | +4.83 | 81.27 | 74.22 | +7.04 | 88.73 | 84.72 | +4.01 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 44 | 67.73 | 58.13 | +9.60 | 82.26 | 71.68 | +10.58 | 89.52 | 84.40 | +5.12 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 45 | 67.36 | 59.96 | +7.40 | 81.46 | 73.38 | +8.07 | 89.34 | 85.09 | +4.25 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 46 | 66.75 | 58.25 | +8.50 | 81.73 | 71.22 | +10.51 | 89.05 | 84.32 | +4.72 |
| **S4 Ours vs 3DINO DA-VPT B2_c050** | **Mean +/- SD** | 67.15 +/- 0.57 | 59.51 +/- 1.40 | 7.64 +/- 1.77 | 81.74 +/- 0.40 | 72.65 +/- 1.23 | 9.08 +/- 1.54 | 89.22 +/- 0.33 | 84.78 +/- 0.44 | 4.44 +/- 0.46 |

#### Ensemble comparisons

| Contrast | Seed | Acc A (%) | Acc B (%) | Δ Acc (pp) | QWK A (%) | QWK B (%) | Δ QWK (pp) | Macro AUC A (%) | Macro AUC B (%) | Δ Macro AUC (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 PEFT: Ours vs no-Ours, hard vote | 42 | 68.58 | 67.54 | +1.04 | 82.65 | 81.66 | +0.99 | 89.63 | 89.37 | +0.27 |
| E1 PEFT: Ours vs no-Ours, hard vote | 43 | 67.60 | 68.09 | -0.49 | 82.40 | 82.38 | +0.01 | 89.73 | 89.76 | -0.03 |
| E1 PEFT: Ours vs no-Ours, hard vote | 44 | 67.60 | 66.75 | +0.86 | 82.15 | 81.12 | +1.03 | 89.79 | 89.49 | +0.30 |
| E1 PEFT: Ours vs no-Ours, hard vote | 45 | 68.34 | 67.36 | +0.98 | 82.28 | 82.10 | +0.19 | 89.80 | 89.65 | +0.16 |
| E1 PEFT: Ours vs no-Ours, hard vote | 46 | 67.05 | 65.89 | +1.16 | 80.95 | 79.84 | +1.11 | 89.10 | 88.74 | +0.36 |
| **E1 PEFT: Ours vs no-Ours, hard vote** | **Mean ± SD** | 67.84 ± 0.62 | 67.13 ± 0.84 | +0.71 ± 0.68 | 82.09 ± 0.66 | 81.42 ± 1.00 | +0.67 ± 0.52 | 89.61 ± 0.29 | 89.40 ± 0.40 | +0.21 ± 0.16 |
| E2 Hybrid: Ours soft mean vs no-Ours weighted soft | 42 | 68.46 | 66.69 | +1.77 | 82.94 | 82.18 | +0.76 | 90.18 | 89.81 | +0.37 |
| E2 Hybrid: Ours soft mean vs no-Ours weighted soft | 43 | 68.22 | 68.58 | -0.37 | 82.86 | 82.52 | +0.35 | 90.05 | 89.81 | +0.24 |
| E2 Hybrid: Ours soft mean vs no-Ours weighted soft | 44 | 68.52 | 68.09 | +0.43 | 83.02 | 82.97 | +0.05 | 90.34 | 90.00 | +0.34 |
| E2 Hybrid: Ours soft mean vs no-Ours weighted soft | 45 | 68.77 | 68.03 | +0.73 | 83.40 | 83.36 | +0.04 | 90.23 | 90.22 | +0.01 |
| E2 Hybrid: Ours soft mean vs no-Ours weighted soft | 46 | 67.48 | 66.87 | +0.61 | 83.06 | 83.14 | -0.08 | 90.06 | 89.85 | +0.21 |
| **E2 Hybrid: Ours soft mean vs no-Ours weighted soft** | **Mean ± SD** | 68.29 ± 0.49 | 67.65 ± 0.83 | +0.64 ± 0.77 | 83.06 ± 0.21 | 82.84 ± 0.48 | +0.22 ± 0.34 | 90.17 ± 0.12 | 89.94 ± 0.18 | +0.24 ± 0.14 |
| E3 Hybrid with Ours vs FFT soft mean | 42 | 68.46 | 66.99 | +1.47 | 82.94 | 82.45 | +0.49 | 90.18 | 89.85 | +0.32 |
| E3 Hybrid with Ours vs FFT soft mean | 43 | 68.22 | 67.79 | +0.43 | 82.86 | 82.76 | +0.11 | 90.05 | 89.70 | +0.35 |
| E3 Hybrid with Ours vs FFT soft mean | 44 | 68.52 | 68.09 | +0.43 | 83.02 | 83.26 | -0.24 | 90.34 | 89.82 | +0.52 |
| E3 Hybrid with Ours vs FFT soft mean | 45 | 68.77 | 67.91 | +0.86 | 83.40 | 83.10 | +0.31 | 90.23 | 90.15 | +0.08 |
| E3 Hybrid with Ours vs FFT soft mean | 46 | 67.48 | 67.30 | +0.18 | 83.06 | 82.70 | +0.36 | 90.06 | 89.85 | +0.21 |
| **E3 Hybrid with Ours vs FFT soft mean** | **Mean ± SD** | 68.29 ± 0.49 | 67.62 ± 0.46 | +0.67 ± 0.51 | 83.06 ± 0.21 | 82.85 ± 0.32 | +0.20 ± 0.28 | 90.17 ± 0.12 | 89.88 ± 0.17 | +0.30 ± 0.17 |


#### Ensemble-versus-single descriptive performance

Each cell is mean +/- sample SD across matched seeds 42-46. These are descriptive
summaries; significance is tested separately below. The strongest member was
selected using mean validation Accuracy over all five seeds: Adaptformer for the
PEFT ensemble (66.33%; Ours single 66.23%; Convpass 65.33%) and DenseNet MoCo
for the hybrid ensemble (68.47%; ResNet 66.68%; Adaptformer 66.33%; Ours single
66.23%). E2 and E3 use the same hybrid-with-Ours configuration, so its
ensemble-versus-single comparisons are shown once.

| Contrast | Accuracy A | Accuracy B | Delta Accuracy (pp) | QWK A | QWK B | Delta QWK (pp) | Macro AUC A | Macro AUC B | Delta Macro AUC (pp) |
|---|---|---|---|---|---|---|---|---|---|
| ES1 PEFT ensemble with Ours vs Ours single | 67.84 +/- 0.62 | 67.15 +/- 0.57 | 0.68 +/- 0.57 | 82.09 +/- 0.66 | 81.74 +/- 0.40 | 0.35 +/- 0.78 | 89.61 +/- 0.29 | 89.22 +/- 0.33 | 0.39 +/- 0.37 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 67.84 +/- 0.62 | 66.10 +/- 0.28 | 1.74 +/- 0.65 | 82.09 +/- 0.66 | 80.89 +/- 0.66 | 1.19 +/- 0.90 | 89.61 +/- 0.29 | 89.05 +/- 0.31 | 0.56 +/- 0.27 |
| ES3 Hybrid ensemble with Ours vs Ours single | 68.29 +/- 0.49 | 67.15 +/- 0.57 | 1.14 +/- 0.47 | 83.06 +/- 0.21 | 81.74 +/- 0.40 | 1.32 +/- 0.47 | 90.17 +/- 0.12 | 89.22 +/- 0.33 | 0.95 +/- 0.23 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 68.29 +/- 0.49 | 66.97 +/- 0.57 | 1.32 +/- 0.45 | 83.06 +/- 0.21 | 82.59 +/- 0.62 | 0.46 +/- 0.48 | 90.17 +/- 0.12 | 89.56 +/- 0.37 | 0.61 +/- 0.33 |

### 10.4 Paired tests and Holm correction

Each per-seed p-value compares the same test scans and matching training seed. It does not test a five-seed mean. Predictions were not averaged across seeds and the 5 x 1,636 rows are not treated as independent cases. The analysis uses cached predictions only; no model was retrained or re-inferred.

S3 and S4 compare the selected full Ours model against the named 3DINO candidates. These are configuration-level comparisons; do not claim that a difference is caused by one module unless the source run manifests establish that the remaining training and model settings match.

E2 and E3 share the same Ours-containing hybrid ensemble, but have different comparators. For Ensemble-vs-Single, that exact hybrid is tested once against Ours single and once against DenseNet single, without duplicating it for E2/E3.

Each per-seed Holm family contains **385 hypotheses**: 11 contrasts x 5 seeds x 7 endpoints (Accuracy, QWK and five class-wise AUC tests).

| Family | Tests included | Holm-adjusted p column | Interpretation |
|---|---|---|---|
| Requested methods | Exact scan-level McNemar for Accuracy, patient-cluster bootstrap for QWK, and scan-level paired DeLong for each KL AUC | `p_holm_requested_385` | McNemar and DeLong treat scans as independent; nominal because knees are clustered by patient. |
| Patient-cluster bootstrap | Patient-cluster bootstrap for Accuracy, QWK and each KL AUC | `p_holm_global_385` | Dependence-aware per-seed family; resamples both knees from each patient together. |

#### Accuracy and QWK, per seed

| Contrast | Seed | Delta Acc (pp) | McNemar p | McNemar Holm | Acc cluster p | Acc cluster 95% CI (pp) | Acc cluster Holm | Delta QWK (pp) | QWK p | QWK requested Holm | QWK cluster Holm | QWK cluster 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| S1 Ours vs DenseNet MoCo full FT | 42 | +1.16 | 0.213 | 1 | 0.2018 | [-0.61, +2.87] | 1 | -0.26 | 0.7602 | 1 | 1 | [-1.83, +1.23] |
| S1 Ours vs DenseNet MoCo full FT | 43 | -0.55 | 0.6003 | 1 | 0.5654 | [-2.32, +1.22] | 1 | -0.41 | 0.5804 | 1 | 1 | [-1.87, +1.04] |
| S1 Ours vs DenseNet MoCo full FT | 44 | +0.49 | 0.6568 | 1 | 0.6344 | [-1.53, +2.51] | 1 | -0.62 | 0.4066 | 1 | 1 | [-2.11, +0.91] |
| S1 Ours vs DenseNet MoCo full FT | 45 | -0.43 | 0.6691 | 1 | 0.6234 | [-2.08, +1.34] | 1 | -1.68 | 0.01698 | 1 | 1 | [-3.04, -0.35] |
| S1 Ours vs DenseNet MoCo full FT | 46 | +0.24 | 0.8507 | 1 | 0.8352 | [-1.65, +2.13] | 1 | -1.31 | 0.08691 | 1 | 1 | [-2.90, +0.11] |
| S2 Ours vs 3DINO Adaptformer | 42 | +1.22 | 0.179 | 1 | 0.1618 | [-0.43, +2.94] | 1 | +1.23 | 0.07992 | 1 | 1 | [-0.16, +2.63] |
| S2 Ours vs 3DINO Adaptformer | 43 | -0.06 | 1 | 1 | 0.963 | [-1.76, +1.66] | 1 | +0.32 | 0.6953 | 1 | 1 | [-1.10, +1.79] |
| S2 Ours vs 3DINO Adaptformer | 44 | +1.65 | 0.07732 | 1 | 0.07992 | [-0.19, +3.36] | 1 | +2.22 | 0.002997 | 0.9261 | 0.9441 | [+0.67, +3.65] |
| S2 Ours vs 3DINO Adaptformer | 45 | +1.59 | 0.1237 | 1 | 0.1339 | [-0.37, +3.72] | 1 | -0.43 | 0.5504 | 1 | 1 | [-1.80, +0.92] |
| S2 Ours vs 3DINO Adaptformer | 46 | +0.86 | 0.3651 | 1 | 0.3317 | [-0.98, +2.57] | 1 | +0.88 | 0.2498 | 1 | 1 | [-0.60, +2.27] |
| S3 Ours vs 3DINO DenseBus weighted sum | 42 | +1.59 | 0.0724 | 1 | 0.04895 | [+0.12, +3.18] | 1 | +0.71 | 0.2468 | 1 | 1 | [-0.44, +1.94] |
| S3 Ours vs 3DINO DenseBus weighted sum | 43 | +1.16 | 0.2174 | 1 | 0.2088 | [-0.67, +2.99] | 1 | +1.34 | 0.03796 | 1 | 1 | [+0.09, +2.58] |
| S3 Ours vs 3DINO DenseBus weighted sum | 44 | +1.10 | 0.2222 | 1 | 0.2188 | [-0.61, +2.75] | 1 | -0.10 | 0.8631 | 1 | 1 | [-1.27, +1.00] |
| S3 Ours vs 3DINO DenseBus weighted sum | 45 | +0.24 | 0.8115 | 1 | 0.7433 | [-1.23, +1.72] | 1 | -0.08 | 0.9051 | 1 | 1 | [-1.35, +1.17] |
| S3 Ours vs 3DINO DenseBus weighted sum | 46 | +0.49 | 0.5598 | 1 | 0.5435 | [-1.04, +1.95] | 1 | +0.77 | 0.1708 | 1 | 1 | [-0.35, +1.91] |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 42 | +7.89 | 5.414e-14 | 2.036e-11 | 0.000999 | [+5.87, +10.05] | 0.3846 | +9.20 | 0.000999 | 0.3287 | 0.3846 | [+7.24, +11.38] |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 43 | +4.83 | 1.218e-05 | 0.004325 | 0.000999 | [+2.69, +6.98] | 0.3846 | +7.04 | 0.000999 | 0.3287 | 0.3846 | [+4.98, +9.32] |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 44 | +9.60 | 1.082e-19 | 4.156e-17 | 0.000999 | [+7.39, +11.74] | 0.3846 | +10.58 | 0.000999 | 0.3287 | 0.3846 | [+8.48, +12.84] |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 45 | +7.40 | 3.326e-12 | 1.241e-09 | 0.000999 | [+5.27, +9.41] | 0.3846 | +8.07 | 0.000999 | 0.3287 | 0.3846 | [+6.15, +10.19] |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 46 | +8.50 | 1.642e-14 | 6.192e-12 | 0.000999 | [+6.34, +10.79] | 0.3846 | +10.51 | 0.000999 | 0.3287 | 0.3846 | [+8.37, +12.82] |
| E1 PEFT ensemble with Ours vs without Ours | 42 | +1.04 | 0.07842 | 1 | 0.06993 | [-0.12, +2.13] | 1 | +0.99 | 0.01499 | 1 | 1 | [+0.25, +1.81] |
| E1 PEFT ensemble with Ours vs without Ours | 43 | -0.49 | 0.403 | 1 | 0.3407 | [-1.41, +0.49] | 1 | +0.01 | 0.983 | 1 | 1 | [-0.82, +0.94] |
| E1 PEFT ensemble with Ours vs without Ours | 44 | +0.86 | 0.1797 | 1 | 0.1868 | [-0.31, +2.19] | 1 | +1.03 | 0.05095 | 1 | 1 | [+0.01, +2.07] |
| E1 PEFT ensemble with Ours vs without Ours | 45 | +0.98 | 0.1214 | 1 | 0.0979 | [-0.12, +2.13] | 1 | +0.19 | 0.6444 | 1 | 1 | [-0.66, +1.05] |
| E1 PEFT ensemble with Ours vs without Ours | 46 | +1.16 | 0.03442 | 1 | 0.03696 | [+0.12, +2.14] | 1 | +1.11 | 0.006993 | 1 | 1 | [+0.29, +1.92] |
| E2 Hybrid with Ours vs without Ours | 42 | +1.77 | 0.002785 | 0.8662 | 0.000999 | [+0.67, +2.93] | 0.3846 | +0.76 | 0.1029 | 1 | 1 | [-0.18, +1.72] |
| E2 Hybrid with Ours vs without Ours | 43 | -0.37 | 0.5764 | 1 | 0.5095 | [-1.34, +0.73] | 1 | +0.35 | 0.3307 | 1 | 1 | [-0.39, +1.12] |
| E2 Hybrid with Ours vs without Ours | 44 | +0.43 | 0.5384 | 1 | 0.4995 | [-0.73, +1.60] | 1 | +0.05 | 0.9141 | 1 | 1 | [-0.77, +0.93] |
| E2 Hybrid with Ours vs without Ours | 45 | +0.73 | 0.2461 | 1 | 0.2188 | [-0.43, +1.78] | 1 | +0.04 | 0.9351 | 1 | 1 | [-0.99, +0.93] |
| E2 Hybrid with Ours vs without Ours | 46 | +0.61 | 0.4264 | 1 | 0.3986 | [-0.73, +2.03] | 1 | -0.08 | 0.8701 | 1 | 1 | [-1.07, +0.93] |
| E3 Hybrid with Ours vs FFT ensemble | 42 | +1.47 | 0.008772 | 1 | 0.006993 | [+0.43, +2.57] | 1 | +0.49 | 0.2128 | 1 | 1 | [-0.25, +1.30] |
| E3 Hybrid with Ours vs FFT ensemble | 43 | +0.43 | 0.5203 | 1 | 0.4585 | [-0.73, +1.53] | 1 | +0.11 | 0.7832 | 1 | 1 | [-0.60, +0.78] |
| E3 Hybrid with Ours vs FFT ensemble | 44 | +0.43 | 0.5052 | 1 | 0.5025 | [-0.80, +1.59] | 1 | -0.24 | 0.5435 | 1 | 1 | [-1.08, +0.56] |
| E3 Hybrid with Ours vs FFT ensemble | 45 | +0.86 | 0.1557 | 1 | 0.1159 | [-0.12, +1.85] | 1 | +0.31 | 0.5145 | 1 | 1 | [-0.60, +1.19] |
| E3 Hybrid with Ours vs FFT ensemble | 46 | +0.18 | 0.8482 | 1 | 0.7942 | [-1.04, +1.47] | 1 | +0.36 | 0.4705 | 1 | 1 | [-0.56, +1.29] |
| ES1 PEFT ensemble with Ours vs Ours single | 42 | +1.04 | 0.1002 | 1 | 0.07592 | [-0.06, +2.14] | 1 | +0.68 | 0.1618 | 1 | 1 | [-0.29, +1.55] |
| ES1 PEFT ensemble with Ours vs Ours single | 43 | +1.22 | 0.08755 | 1 | 0.07692 | [-0.06, +2.57] | 1 | +1.13 | 0.03397 | 1 | 1 | [+0.07, +2.15] |
| ES1 PEFT ensemble with Ours vs Ours single | 44 | -0.12 | 0.9152 | 1 | 0.8501 | [-1.16, +1.04] | 1 | -0.11 | 0.8192 | 1 | 1 | [-0.99, +0.90] |
| ES1 PEFT ensemble with Ours vs Ours single | 45 | +0.98 | 0.1093 | 1 | 0.09191 | [-0.12, +2.08] | 1 | +0.83 | 0.05095 | 1 | 1 | [-0.01, +1.64] |
| ES1 PEFT ensemble with Ours vs Ours single | 46 | +0.31 | 0.6609 | 1 | 0.5904 | [-0.73, +1.40] | 1 | -0.78 | 0.1249 | 1 | 1 | [-1.76, +0.20] |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 42 | +2.26 | 0.0006408 | 0.2134 | 0.000999 | [+1.04, +3.61] | 0.3846 | +1.91 | 0.000999 | 0.3287 | 0.3846 | [+0.99, +2.94] |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 43 | +1.16 | 0.07562 | 1 | 0.05594 | [-0.06, +2.26] | 1 | +1.45 | 0.01399 | 1 | 1 | [+0.37, +2.60] |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 44 | +1.53 | 0.0414 | 1 | 0.04496 | [+0.06, +2.99] | 1 | +2.11 | 0.000999 | 0.3287 | 0.3846 | [+1.07, +3.20] |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 45 | +2.57 | 0.002282 | 0.7153 | 0.001998 | [+0.92, +4.29] | 0.6573 | +0.40 | 0.4815 | 1 | 1 | [-0.65, +1.57] |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 46 | +1.16 | 0.107 | 1 | 0.1059 | [-0.25, +2.52] | 1 | +0.10 | 0.8681 | 1 | 1 | [-0.96, +1.18] |
| ES3 Hybrid ensemble with Ours vs Ours single | 42 | +0.92 | 0.2176 | 1 | 0.1968 | [-0.49, +2.38] | 1 | +0.97 | 0.08392 | 1 | 1 | [-0.15, +2.11] |
| ES3 Hybrid ensemble with Ours vs Ours single | 43 | +1.83 | 0.02157 | 1 | 0.01698 | [+0.37, +3.37] | 1 | +1.60 | 0.01698 | 1 | 1 | [+0.34, +2.87] |
| ES3 Hybrid ensemble with Ours vs Ours single | 44 | +0.79 | 0.332 | 1 | 0.2897 | [-0.61, +2.27] | 1 | +0.76 | 0.2138 | 1 | 1 | [-0.37, +1.91] |
| ES3 Hybrid ensemble with Ours vs Ours single | 45 | +1.41 | 0.05789 | 1 | 0.04096 | [+0.06, +2.75] | 1 | +1.94 | 0.000999 | 0.3287 | 0.3846 | [+0.86, +3.15] |
| ES3 Hybrid ensemble with Ours vs Ours single | 46 | +0.73 | 0.3271 | 1 | 0.2837 | [-0.55, +2.14] | 1 | +1.33 | 0.00999 | 1 | 1 | [+0.28, +2.38] |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 42 | +2.08 | 0.001867 | 0.5917 | 0.002997 | [+0.79, +3.41] | 0.9441 | +0.71 | 0.2008 | 1 | 1 | [-0.35, +1.74] |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 43 | +1.28 | 0.07321 | 1 | 0.06294 | [-0.06, +2.57] | 1 | +1.18 | 0.02398 | 1 | 1 | [+0.25, +2.18] |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 44 | +1.28 | 0.08481 | 1 | 0.07992 | [-0.12, +2.63] | 1 | +0.14 | 0.7862 | 1 | 1 | [-0.98, +1.19] |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 45 | +0.98 | 0.1561 | 1 | 0.1269 | [-0.24, +2.14] | 1 | +0.26 | 0.6034 | 1 | 1 | [-0.73, +1.27] |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 46 | +0.98 | 0.2414 | 1 | 0.2188 | [-0.55, +2.51] | 1 | +0.02 | 0.974 | 1 | 1 | [-1.04, +1.22] |

#### Class-wise AUC, per seed

| Contrast | Seed | KL grade | Delta AUC (pp) | DeLong p | DeLong Holm | Patient bootstrap p | Patient bootstrap 95% CI (pp) | Patient bootstrap Holm |
|---|---:|---|---:|---:|---:|---:|---|---:|
| S1 Ours vs DenseNet MoCo full FT | 42 | KL0 | -0.53 | 0.155 | 1 | 0.1728 | [-1.25, +0.26] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 42 | KL1 | +1.19 | 0.2916 | 1 | 0.2937 | [-0.88, +3.61] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 42 | KL2 | -0.89 | 0.1304 | 1 | 0.1409 | [-2.01, +0.27] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 42 | KL3 | +0.32 | 0.2952 | 1 | 0.2987 | [-0.25, +0.95] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 42 | KL4 | -0.16 | 0.3613 | 1 | 0.3397 | [-0.49, +0.15] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 43 | KL0 | -1.18 | 0.002278 | 0.7153 | 0.004995 | [-1.97, -0.41] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 43 | KL1 | -0.44 | 0.7185 | 1 | 0.7722 | [-2.85, +1.99] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 43 | KL2 | -0.82 | 0.1199 | 1 | 0.1429 | [-1.92, +0.19] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 43 | KL3 | +0.82 | 0.02243 | 1 | 0.02398 | [+0.17, +1.55] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 43 | KL4 | -0.01 | 0.9204 | 1 | 0.9161 | [-0.23, +0.23] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 44 | KL0 | -1.24 | 0.001802 | 0.5729 | 0.004995 | [-2.08, -0.44] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 44 | KL1 | +1.73 | 0.1807 | 1 | 0.2048 | [-0.92, +4.25] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 44 | KL2 | -0.86 | 0.1799 | 1 | 0.1968 | [-2.16, +0.41] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 44 | KL3 | +0.15 | 0.6168 | 1 | 0.6593 | [-0.49, +0.78] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 44 | KL4 | -0.01 | 0.9209 | 1 | 0.9271 | [-0.29, +0.28] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 45 | KL0 | -0.98 | 0.01285 | 1 | 0.01998 | [-1.86, -0.23] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 45 | KL1 | -0.57 | 0.6127 | 1 | 0.5984 | [-2.79, +1.44] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 45 | KL2 | -1.52 | 0.006341 | 1 | 0.01399 | [-2.80, -0.34] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 45 | KL3 | -0.43 | 0.213 | 1 | 0.2368 | [-1.16, +0.23] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 45 | KL4 | -0.23 | 0.05979 | 1 | 0.06993 | [-0.47, +0.00] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 46 | KL0 | -1.29 | 0.001168 | 0.3738 | 0.001998 | [-2.10, -0.50] | 0.6573 |
| S1 Ours vs DenseNet MoCo full FT | 46 | KL1 | -0.30 | 0.804 | 1 | 0.8072 | [-2.79, +2.08] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 46 | KL2 | -1.60 | 0.01106 | 1 | 0.02098 | [-2.86, -0.28] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 46 | KL3 | +0.54 | 0.09817 | 1 | 0.1219 | [-0.14, +1.27] | 1 |
| S1 Ours vs DenseNet MoCo full FT | 46 | KL4 | -0.26 | 0.05311 | 1 | 0.05295 | [-0.55, -0.03] | 1 |
| S2 Ours vs 3DINO Adaptformer | 42 | KL0 | +0.90 | 0.008106 | 1 | 0.01199 | [+0.26, +1.58] | 1 |
| S2 Ours vs 3DINO Adaptformer | 42 | KL1 | +1.40 | 0.1654 | 1 | 0.1788 | [-0.62, +3.31] | 1 |
| S2 Ours vs 3DINO Adaptformer | 42 | KL2 | +0.12 | 0.7951 | 1 | 0.8032 | [-0.71, +1.04] | 1 |
| S2 Ours vs 3DINO Adaptformer | 42 | KL3 | +0.05 | 0.8435 | 1 | 0.8571 | [-0.48, +0.66] | 1 |
| S2 Ours vs 3DINO Adaptformer | 42 | KL4 | +0.08 | 0.4688 | 1 | 0.4695 | [-0.14, +0.32] | 1 |
| S2 Ours vs 3DINO Adaptformer | 43 | KL0 | -0.70 | 0.04739 | 1 | 0.04895 | [-1.41, -0.05] | 1 |
| S2 Ours vs 3DINO Adaptformer | 43 | KL1 | -3.77 | 0.0003793 | 0.1275 | 0.000999 | [-5.83, -1.63] | 0.3846 |
| S2 Ours vs 3DINO Adaptformer | 43 | KL2 | +0.58 | 0.2293 | 1 | 0.2168 | [-0.32, +1.44] | 1 |
| S2 Ours vs 3DINO Adaptformer | 43 | KL3 | +0.31 | 0.2083 | 1 | 0.2148 | [-0.13, +0.83] | 1 |
| S2 Ours vs 3DINO Adaptformer | 43 | KL4 | +0.05 | 0.6863 | 1 | 0.6973 | [-0.20, +0.30] | 1 |
| S2 Ours vs 3DINO Adaptformer | 44 | KL0 | +0.42 | 0.2458 | 1 | 0.2607 | [-0.30, +1.10] | 1 |
| S2 Ours vs 3DINO Adaptformer | 44 | KL1 | +0.31 | 0.7441 | 1 | 0.7403 | [-1.62, +2.10] | 1 |
| S2 Ours vs 3DINO Adaptformer | 44 | KL2 | +0.49 | 0.3802 | 1 | 0.3936 | [-0.59, +1.54] | 1 |
| S2 Ours vs 3DINO Adaptformer | 44 | KL3 | -0.24 | 0.3851 | 1 | 0.4296 | [-0.81, +0.34] | 1 |
| S2 Ours vs 3DINO Adaptformer | 44 | KL4 | +0.02 | 0.874 | 1 | 0.8891 | [-0.21, +0.24] | 1 |
| S2 Ours vs 3DINO Adaptformer | 45 | KL0 | +0.37 | 0.3018 | 1 | 0.2977 | [-0.32, +1.08] | 1 |
| S2 Ours vs 3DINO Adaptformer | 45 | KL1 | +1.36 | 0.1809 | 1 | 0.1988 | [-0.74, +3.22] | 1 |
| S2 Ours vs 3DINO Adaptformer | 45 | KL2 | +1.37 | 0.004851 | 1 | 0.004995 | [+0.47, +2.32] | 1 |
| S2 Ours vs 3DINO Adaptformer | 45 | KL3 | -0.61 | 0.04231 | 1 | 0.04595 | [-1.24, -0.02] | 1 |
| S2 Ours vs 3DINO Adaptformer | 45 | KL4 | +0.01 | 0.9106 | 1 | 0.9231 | [-0.23, +0.27] | 1 |
| S2 Ours vs 3DINO Adaptformer | 46 | KL0 | +0.49 | 0.1532 | 1 | 0.1708 | [-0.19, +1.21] | 1 |
| S2 Ours vs 3DINO Adaptformer | 46 | KL1 | +0.05 | 0.9581 | 1 | 0.96 | [-2.02, +2.15] | 1 |
| S2 Ours vs 3DINO Adaptformer | 46 | KL2 | +0.69 | 0.1579 | 1 | 0.1918 | [-0.29, +1.66] | 1 |
| S2 Ours vs 3DINO Adaptformer | 46 | KL3 | +0.43 | 0.1144 | 1 | 0.1319 | [-0.12, +1.01] | 1 |
| S2 Ours vs 3DINO Adaptformer | 46 | KL4 | -0.05 | 0.7568 | 1 | 0.7762 | [-0.36, +0.25] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 42 | KL0 | +0.39 | 0.1467 | 1 | 0.1818 | [-0.14, +0.93] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 42 | KL1 | -0.09 | 0.9171 | 1 | 0.9181 | [-1.64, +1.46] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 42 | KL2 | +0.73 | 0.0618 | 1 | 0.07592 | [-0.09, +1.55] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 42 | KL3 | -0.08 | 0.6998 | 1 | 0.7193 | [-0.52, +0.31] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 42 | KL4 | +0.06 | 0.5773 | 1 | 0.5864 | [-0.18, +0.29] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 43 | KL0 | +0.39 | 0.2066 | 1 | 0.1948 | [-0.20, +1.01] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 43 | KL1 | -2.34 | 0.03088 | 1 | 0.02498 | [-4.44, -0.35] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 43 | KL2 | +1.01 | 0.02618 | 1 | 0.02098 | [+0.13, +1.91] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 43 | KL3 | +0.30 | 0.196 | 1 | 0.2028 | [-0.14, +0.81] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 43 | KL4 | +0.04 | 0.6732 | 1 | 0.6573 | [-0.16, +0.25] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 44 | KL0 | +0.13 | 0.6311 | 1 | 0.6414 | [-0.44, +0.63] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 44 | KL1 | +0.25 | 0.7483 | 1 | 0.7792 | [-1.44, +1.68] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 44 | KL2 | -0.02 | 0.9707 | 1 | 0.975 | [-0.77, +0.72] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 44 | KL3 | -0.30 | 0.1411 | 1 | 0.1648 | [-0.73, +0.09] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 44 | KL4 | -0.10 | 0.289 | 1 | 0.3317 | [-0.32, +0.08] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 45 | KL0 | -0.24 | 0.3876 | 1 | 0.3936 | [-0.81, +0.28] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 45 | KL1 | -0.01 | 0.9884 | 1 | 0.986 | [-1.72, +1.76] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 45 | KL2 | +0.15 | 0.6832 | 1 | 0.6653 | [-0.58, +0.93] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 45 | KL3 | -0.63 | 0.01609 | 1 | 0.01798 | [-1.20, -0.18] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 45 | KL4 | -0.08 | 0.2798 | 1 | 0.2927 | [-0.24, +0.07] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 46 | KL0 | +0.61 | 0.02407 | 1 | 0.03297 | [+0.06, +1.19] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 46 | KL1 | +0.11 | 0.8938 | 1 | 0.8921 | [-1.55, +1.76] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 46 | KL2 | +0.34 | 0.3721 | 1 | 0.4036 | [-0.39, +1.09] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 46 | KL3 | +0.12 | 0.5562 | 1 | 0.5684 | [-0.31, +0.54] | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | 46 | KL4 | -0.19 | 0.02145 | 1 | 0.02498 | [-0.36, -0.04] | 1 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 42 | KL0 | +2.58 | 2.891e-07 | 0.0001049 | 0.000999 | [+1.53, +3.67] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 42 | KL1 | +6.24 | 3.917e-06 | 0.001394 | 0.000999 | [+3.65, +8.97] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 42 | KL2 | +7.01 | 1.086e-18 | 4.126e-16 | 0.000999 | [+5.52, +8.74] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 42 | KL3 | +4.48 | 7.563e-13 | 2.828e-10 | 0.000999 | [+3.35, +5.83] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 42 | KL4 | +0.27 | 0.1648 | 1 | 0.1409 | [-0.10, +0.63] | 1 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 43 | KL0 | +2.09 | 0.0001027 | 0.03563 | 0.001998 | [+0.93, +3.22] | 0.6573 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 43 | KL1 | +5.37 | 0.0001122 | 0.03882 | 0.001998 | [+2.69, +8.17] | 0.6573 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 43 | KL2 | +7.58 | 2.349e-19 | 8.975e-17 | 0.000999 | [+5.87, +9.29] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 43 | KL3 | +4.43 | 7.526e-13 | 2.822e-10 | 0.000999 | [+3.29, +5.73] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 43 | KL4 | +0.59 | 0.009791 | 1 | 0.01299 | [+0.15, +1.04] | 1 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 44 | KL0 | +2.60 | 1.172e-07 | 4.276e-05 | 0.000999 | [+1.55, +3.70] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 44 | KL1 | +8.94 | 2.57e-11 | 9.561e-09 | 0.000999 | [+6.04, +11.72] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 44 | KL2 | +8.33 | 4.636e-24 | 1.785e-21 | 0.000999 | [+6.55, +10.03] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 44 | KL3 | +5.22 | 5.357e-15 | 2.025e-12 | 0.000999 | [+3.92, +6.52] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 44 | KL4 | +0.50 | 0.03981 | 1 | 0.03397 | [+0.07, +0.99] | 1 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 45 | KL0 | +2.45 | 1.09e-06 | 0.0003903 | 0.000999 | [+1.44, +3.50] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 45 | KL1 | +7.13 | 4.96e-08 | 1.825e-05 | 0.000999 | [+4.66, +9.75] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 45 | KL2 | +7.13 | 1.19e-19 | 4.557e-17 | 0.000999 | [+5.55, +8.77] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 45 | KL3 | +4.02 | 1.457e-10 | 5.406e-08 | 0.000999 | [+2.89, +5.15] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 45 | KL4 | +0.52 | 0.03902 | 1 | 0.04795 | [+0.04, +1.07] | 1 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 46 | KL0 | +2.71 | 1.323e-07 | 4.815e-05 | 0.000999 | [+1.58, +3.79] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 46 | KL1 | +7.88 | 1.711e-09 | 6.313e-07 | 0.000999 | [+5.41, +10.59] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 46 | KL2 | +7.55 | 3.486e-19 | 1.328e-16 | 0.000999 | [+5.93, +9.35] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 46 | KL3 | +5.04 | 4.069e-15 | 1.542e-12 | 0.000999 | [+3.89, +6.36] | 0.3846 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | 46 | KL4 | +0.42 | 0.05962 | 1 | 0.05195 | [+0.04, +0.89] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 42 | KL0 | +0.35 | 0.00101 | 0.3287 | 0.001998 | [+0.13, +0.56] | 0.6573 |
| E1 PEFT ensemble with Ours vs without Ours | 42 | KL1 | +0.50 | 0.08763 | 1 | 0.08791 | [-0.07, +1.08] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 42 | KL2 | +0.31 | 0.04348 | 1 | 0.05694 | [-0.01, +0.62] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 42 | KL3 | +0.14 | 0.07625 | 1 | 0.09391 | [-0.01, +0.31] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 42 | KL4 | +0.03 | 0.375 | 1 | 0.4276 | [-0.04, +0.11] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 43 | KL0 | -0.02 | 0.8221 | 1 | 0.8012 | [-0.22, +0.20] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 43 | KL1 | -0.54 | 0.08979 | 1 | 0.08192 | [-1.18, +0.05] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 43 | KL2 | +0.25 | 0.1145 | 1 | 0.1229 | [-0.06, +0.59] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 43 | KL3 | +0.12 | 0.1111 | 1 | 0.1189 | [-0.02, +0.26] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 43 | KL4 | +0.02 | 0.4968 | 1 | 0.5175 | [-0.04, +0.09] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 44 | KL0 | +0.19 | 0.07281 | 1 | 0.07193 | [-0.02, +0.39] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 44 | KL1 | +0.60 | 0.0472 | 1 | 0.04595 | [-0.00, +1.18] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 44 | KL2 | +0.57 | 0.001518 | 0.4843 | 0.002997 | [+0.19, +0.91] | 0.9441 |
| E1 PEFT ensemble with Ours vs without Ours | 44 | KL3 | +0.14 | 0.1363 | 1 | 0.1648 | [-0.05, +0.33] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 44 | KL4 | +0.03 | 0.4033 | 1 | 0.4296 | [-0.05, +0.11] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 45 | KL0 | +0.09 | 0.3194 | 1 | 0.3127 | [-0.09, +0.27] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 45 | KL1 | +0.55 | 0.08636 | 1 | 0.09391 | [-0.05, +1.23] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 45 | KL2 | +0.27 | 0.05907 | 1 | 0.05894 | [-0.00, +0.55] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 45 | KL3 | -0.11 | 0.1127 | 1 | 0.1229 | [-0.25, +0.04] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 45 | KL4 | -0.01 | 0.8188 | 1 | 0.8541 | [-0.07, +0.05] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 46 | KL0 | +0.28 | 0.01406 | 1 | 0.01598 | [+0.05, +0.51] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 46 | KL1 | +0.62 | 0.134 | 1 | 0.1309 | [-0.16, +1.42] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 46 | KL2 | +0.59 | 0.0009647 | 0.3183 | 0.000999 | [+0.23, +0.93] | 0.3846 |
| E1 PEFT ensemble with Ours vs without Ours | 46 | KL3 | +0.33 | 0.003007 | 0.9262 | 0.006993 | [+0.13, +0.57] | 1 |
| E1 PEFT ensemble with Ours vs without Ours | 46 | KL4 | +0.00 | 0.89 | 1 | 0.9041 | [-0.06, +0.07] | 1 |
| E2 Hybrid with Ours vs without Ours | 42 | KL0 | +0.16 | 0.3379 | 1 | 0.3497 | [-0.16, +0.51] | 1 |
| E2 Hybrid with Ours vs without Ours | 42 | KL1 | +1.42 | 0.007677 | 1 | 0.00999 | [+0.42, +2.47] | 1 |
| E2 Hybrid with Ours vs without Ours | 42 | KL2 | +0.03 | 0.9059 | 1 | 0.9091 | [-0.50, +0.62] | 1 |
| E2 Hybrid with Ours vs without Ours | 42 | KL3 | +0.22 | 0.08776 | 1 | 0.1019 | [-0.03, +0.49] | 1 |
| E2 Hybrid with Ours vs without Ours | 42 | KL4 | +0.01 | 0.8945 | 1 | 0.8961 | [-0.12, +0.14] | 1 |
| E2 Hybrid with Ours vs without Ours | 43 | KL0 | -0.08 | 0.5565 | 1 | 0.5804 | [-0.36, +0.20] | 1 |
| E2 Hybrid with Ours vs without Ours | 43 | KL1 | +0.80 | 0.08392 | 1 | 0.1269 | [-0.21, +1.89] | 1 |
| E2 Hybrid with Ours vs without Ours | 43 | KL2 | +0.19 | 0.29 | 1 | 0.3207 | [-0.17, +0.56] | 1 |
| E2 Hybrid with Ours vs without Ours | 43 | KL3 | +0.33 | 0.002033 | 0.6425 | 0.000999 | [+0.12, +0.54] | 0.3846 |
| E2 Hybrid with Ours vs without Ours | 43 | KL4 | -0.03 | 0.5457 | 1 | 0.5804 | [-0.14, +0.07] | 1 |
| E2 Hybrid with Ours vs without Ours | 44 | KL0 | -0.06 | 0.651 | 1 | 0.6543 | [-0.32, +0.21] | 1 |
| E2 Hybrid with Ours vs without Ours | 44 | KL1 | +1.39 | 0.006124 | 1 | 0.007992 | [+0.40, +2.42] | 1 |
| E2 Hybrid with Ours vs without Ours | 44 | KL2 | +0.12 | 0.5814 | 1 | 0.5854 | [-0.36, +0.61] | 1 |
| E2 Hybrid with Ours vs without Ours | 44 | KL3 | +0.22 | 0.02934 | 1 | 0.02398 | [+0.04, +0.41] | 1 |
| E2 Hybrid with Ours vs without Ours | 44 | KL4 | +0.04 | 0.3766 | 1 | 0.3846 | [-0.05, +0.15] | 1 |
| E2 Hybrid with Ours vs without Ours | 45 | KL0 | +0.07 | 0.6846 | 1 | 0.6963 | [-0.30, +0.45] | 1 |
| E2 Hybrid with Ours vs without Ours | 45 | KL1 | +0.18 | 0.7555 | 1 | 0.7572 | [-1.01, +1.33] | 1 |
| E2 Hybrid with Ours vs without Ours | 45 | KL2 | -0.29 | 0.2442 | 1 | 0.2817 | [-0.86, +0.25] | 1 |
| E2 Hybrid with Ours vs without Ours | 45 | KL3 | +0.18 | 0.1452 | 1 | 0.2028 | [-0.09, +0.47] | 1 |
| E2 Hybrid with Ours vs without Ours | 45 | KL4 | -0.06 | 0.2333 | 1 | 0.2388 | [-0.18, +0.05] | 1 |
| E2 Hybrid with Ours vs without Ours | 46 | KL0 | -0.15 | 0.4123 | 1 | 0.4446 | [-0.52, +0.22] | 1 |
| E2 Hybrid with Ours vs without Ours | 46 | KL1 | +0.85 | 0.1122 | 1 | 0.1249 | [-0.25, +2.02] | 1 |
| E2 Hybrid with Ours vs without Ours | 46 | KL2 | -0.07 | 0.8091 | 1 | 0.8152 | [-0.64, +0.44] | 1 |
| E2 Hybrid with Ours vs without Ours | 46 | KL3 | +0.46 | 0.00303 | 0.9301 | 0.008991 | [+0.13, +0.80] | 1 |
| E2 Hybrid with Ours vs without Ours | 46 | KL4 | -0.03 | 0.5333 | 1 | 0.5574 | [-0.15, +0.07] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 42 | KL0 | +0.01 | 0.9454 | 1 | 0.9441 | [-0.30, +0.32] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 42 | KL1 | +0.74 | 0.137 | 1 | 0.1668 | [-0.25, +1.85] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 42 | KL2 | +0.41 | 0.08207 | 1 | 0.09391 | [-0.04, +0.92] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 42 | KL3 | +0.47 | 0.0002505 | 0.08566 | 0.001998 | [+0.23, +0.74] | 0.6573 |
| E3 Hybrid with Ours vs FFT ensemble | 42 | KL4 | -0.01 | 0.8844 | 1 | 0.8581 | [-0.13, +0.12] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 43 | KL0 | +0.17 | 0.3046 | 1 | 0.3367 | [-0.17, +0.53] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 43 | KL1 | +0.84 | 0.1507 | 1 | 0.1489 | [-0.32, +2.04] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 43 | KL2 | +0.17 | 0.4606 | 1 | 0.4785 | [-0.28, +0.61] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 43 | KL3 | +0.52 | 0.0009532 | 0.3155 | 0.002997 | [+0.21, +0.83] | 0.9441 |
| E3 Hybrid with Ours vs FFT ensemble | 43 | KL4 | +0.05 | 0.3164 | 1 | 0.3177 | [-0.05, +0.14] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 44 | KL0 | -0.04 | 0.7958 | 1 | 0.8092 | [-0.37, +0.25] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 44 | KL1 | +1.52 | 0.002388 | 0.745 | 0.001998 | [+0.50, +2.56] | 0.6573 |
| E3 Hybrid with Ours vs FFT ensemble | 44 | KL2 | +0.62 | 0.0114 | 1 | 0.01299 | [+0.13, +1.11] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 44 | KL3 | +0.46 | 0.0003178 | 0.1081 | 0.001998 | [+0.21, +0.72] | 0.6573 |
| E3 Hybrid with Ours vs FFT ensemble | 44 | KL4 | +0.06 | 0.3533 | 1 | 0.3646 | [-0.05, +0.19] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 45 | KL0 | -0.04 | 0.8189 | 1 | 0.8222 | [-0.39, +0.31] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 45 | KL1 | +0.20 | 0.7044 | 1 | 0.7113 | [-0.91, +1.23] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 45 | KL2 | -0.17 | 0.4913 | 1 | 0.5055 | [-0.67, +0.37] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 45 | KL3 | +0.38 | 0.006018 | 1 | 0.01499 | [+0.10, +0.70] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 45 | KL4 | +0.01 | 0.8254 | 1 | 0.8312 | [-0.10, +0.13] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 46 | KL0 | -0.12 | 0.4379 | 1 | 0.4705 | [-0.46, +0.19] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 46 | KL1 | +0.75 | 0.1321 | 1 | 0.1598 | [-0.27, +1.73] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 46 | KL2 | +0.00 | 1 | 1 | 1 | [-0.55, +0.48] | 1 |
| E3 Hybrid with Ours vs FFT ensemble | 46 | KL3 | +0.43 | 0.000923 | 0.3064 | 0.001998 | [+0.17, +0.69] | 0.6573 |
| E3 Hybrid with Ours vs FFT ensemble | 46 | KL4 | -0.00 | 0.9825 | 1 | 0.984 | [-0.11, +0.11] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 42 | KL0 | +0.03 | 0.8824 | 1 | 0.8801 | [-0.34, +0.43] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 42 | KL1 | -0.03 | 0.9577 | 1 | 0.971 | [-1.28, +1.20] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 42 | KL2 | +0.52 | 0.04911 | 1 | 0.05894 | [+0.00, +1.07] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 42 | KL3 | +0.28 | 0.09121 | 1 | 0.07193 | [-0.02, +0.57] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 42 | KL4 | +0.04 | 0.5407 | 1 | 0.5305 | [-0.09, +0.17] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 43 | KL0 | +0.87 | 4.254e-05 | 0.01493 | 0.000999 | [+0.44, +1.34] | 0.3846 |
| ES1 PEFT ensemble with Ours vs Ours single | 43 | KL1 | +3.33 | 1.935e-06 | 0.0006908 | 0.000999 | [+1.99, +4.82] | 0.3846 |
| ES1 PEFT ensemble with Ours vs Ours single | 43 | KL2 | +0.59 | 0.04734 | 1 | 0.04396 | [+0.07, +1.19] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 43 | KL3 | +0.19 | 0.1653 | 1 | 0.1518 | [-0.07, +0.47] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 43 | KL4 | +0.02 | 0.795 | 1 | 0.7942 | [-0.15, +0.20] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 44 | KL0 | +0.38 | 0.06572 | 1 | 0.06194 | [-0.01, +0.78] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 44 | KL1 | +0.26 | 0.6754 | 1 | 0.6543 | [-0.91, +1.47] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 44 | KL2 | +0.41 | 0.1735 | 1 | 0.1978 | [-0.19, +1.03] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 44 | KL3 | +0.30 | 0.04838 | 1 | 0.05594 | [-0.01, +0.59] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 44 | KL4 | +0.03 | 0.7082 | 1 | 0.7333 | [-0.12, +0.18] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 45 | KL0 | +0.55 | 0.01357 | 1 | 0.01698 | [+0.12, +0.98] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 45 | KL1 | +0.28 | 0.6723 | 1 | 0.7043 | [-1.00, +1.62] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 45 | KL2 | +0.49 | 0.1055 | 1 | 0.0959 | [-0.07, +1.11] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 45 | KL3 | +0.93 | 0.0001636 | 0.05627 | 0.000999 | [+0.51, +1.48] | 0.3846 |
| ES1 PEFT ensemble with Ours vs Ours single | 45 | KL4 | +0.06 | 0.3207 | 1 | 0.3297 | [-0.05, +0.20] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 46 | KL0 | +0.09 | 0.6495 | 1 | 0.6583 | [-0.32, +0.44] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 46 | KL1 | +0.18 | 0.7756 | 1 | 0.7572 | [-1.05, +1.54] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 46 | KL2 | +0.02 | 0.9455 | 1 | 0.95 | [-0.54, +0.64] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 46 | KL3 | -0.07 | 0.6331 | 1 | 0.6503 | [-0.38, +0.24] | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | 46 | KL4 | +0.06 | 0.5042 | 1 | 0.5185 | [-0.14, +0.26] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 42 | KL0 | +0.93 | 2.002e-05 | 0.007067 | 0.000999 | [+0.52, +1.32] | 0.3846 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 42 | KL1 | +1.37 | 0.04264 | 1 | 0.05195 | [+0.10, +2.78] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 42 | KL2 | +0.64 | 0.04322 | 1 | 0.04396 | [+0.03, +1.29] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 42 | KL3 | +0.33 | 0.07826 | 1 | 0.1179 | [-0.04, +0.76] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 42 | KL4 | +0.12 | 0.08016 | 1 | 0.09491 | [-0.01, +0.28] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 43 | KL0 | +0.16 | 0.4607 | 1 | 0.4605 | [-0.24, +0.62] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 43 | KL1 | -0.45 | 0.498 | 1 | 0.4955 | [-1.67, +0.87] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 43 | KL2 | +1.16 | 0.0003522 | 0.1187 | 0.000999 | [+0.50, +1.84] | 0.3846 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 43 | KL3 | +0.50 | 0.003058 | 0.9357 | 0.006993 | [+0.18, +0.86] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 43 | KL4 | +0.07 | 0.3352 | 1 | 0.3377 | [-0.07, +0.23] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 44 | KL0 | +0.80 | 0.0004141 | 0.1387 | 0.000999 | [+0.38, +1.26] | 0.3846 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 44 | KL1 | +0.57 | 0.426 | 1 | 0.4466 | [-0.86, +1.95] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 44 | KL2 | +0.89 | 0.008559 | 1 | 0.01099 | [+0.20, +1.55] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 44 | KL3 | +0.06 | 0.7159 | 1 | 0.7363 | [-0.24, +0.39] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 44 | KL4 | +0.04 | 0.5235 | 1 | 0.5255 | [-0.09, +0.18] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 45 | KL0 | +0.92 | 2.589e-05 | 0.009114 | 0.001998 | [+0.48, +1.41] | 0.6573 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 45 | KL1 | +1.64 | 0.00698 | 1 | 0.01299 | [+0.41, +2.84] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 45 | KL2 | +1.86 | 6.545e-08 | 2.396e-05 | 0.000999 | [+1.22, +2.53] | 0.3846 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 45 | KL3 | +0.32 | 0.04827 | 1 | 0.06394 | [-0.02, +0.65] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 45 | KL4 | +0.08 | 0.3866 | 1 | 0.4026 | [-0.09, +0.29] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 46 | KL0 | +0.58 | 0.008256 | 1 | 0.008991 | [+0.14, +1.01] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 46 | KL1 | +0.24 | 0.7067 | 1 | 0.6863 | [-1.01, +1.39] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 46 | KL2 | +0.71 | 0.02992 | 1 | 0.03796 | [+0.03, +1.38] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 46 | KL3 | +0.35 | 0.04103 | 1 | 0.04396 | [+0.01, +0.70] | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | 46 | KL4 | +0.01 | 0.8687 | 1 | 0.8941 | [-0.17, +0.19] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 42 | KL0 | +0.86 | 0.0001291 | 0.04455 | 0.000999 | [+0.41, +1.36] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 42 | KL1 | +0.94 | 0.1588 | 1 | 0.1898 | [-0.42, +2.39] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 42 | KL2 | +1.42 | 1.481e-05 | 0.005242 | 0.000999 | [+0.73, +2.14] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 42 | KL3 | +0.19 | 0.3098 | 1 | 0.3407 | [-0.19, +0.55] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 42 | KL4 | +0.14 | 0.1981 | 1 | 0.1878 | [-0.06, +0.35] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 43 | KL0 | +1.50 | 8.635e-10 | 3.195e-07 | 0.000999 | [+1.03, +2.02] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 43 | KL1 | +3.52 | 7.67e-07 | 0.0002754 | 0.000999 | [+2.04, +5.03] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 43 | KL2 | +1.34 | 4.554e-05 | 0.01594 | 0.000999 | [+0.70, +1.94] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 43 | KL3 | +0.16 | 0.3502 | 1 | 0.3776 | [-0.17, +0.50] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 43 | KL4 | +0.07 | 0.2949 | 1 | 0.3027 | [-0.06, +0.22] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 44 | KL0 | +1.29 | 7.229e-07 | 0.0002603 | 0.000999 | [+0.77, +1.84] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 44 | KL1 | +0.82 | 0.2847 | 1 | 0.3257 | [-0.90, +2.49] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 44 | KL2 | +1.46 | 0.0002442 | 0.08375 | 0.001998 | [+0.68, +2.27] | 0.6573 |
| ES3 Hybrid ensemble with Ours vs Ours single | 44 | KL3 | +0.45 | 0.02358 | 1 | 0.04695 | [+0.05, +0.91] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 44 | KL4 | +0.11 | 0.201 | 1 | 0.1998 | [-0.05, +0.29] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 45 | KL0 | +1.22 | 4.686e-07 | 0.0001692 | 0.000999 | [+0.75, +1.72] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 45 | KL1 | +1.02 | 0.1275 | 1 | 0.1379 | [-0.29, +2.38] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 45 | KL2 | +1.34 | 5.356e-05 | 0.01869 | 0.000999 | [+0.69, +2.03] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 45 | KL3 | +0.73 | 0.002113 | 0.6656 | 0.001998 | [+0.27, +1.20] | 0.6573 |
| ES3 Hybrid ensemble with Ours vs Ours single | 45 | KL4 | +0.17 | 0.04055 | 1 | 0.05594 | [+0.01, +0.35] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 46 | KL0 | +1.28 | 5.649e-08 | 2.073e-05 | 0.000999 | [+0.79, +1.77] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 46 | KL1 | +1.57 | 0.03721 | 1 | 0.04995 | [-0.05, +2.99] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 46 | KL2 | +1.82 | 3.845e-07 | 0.0001392 | 0.000999 | [+1.10, +2.61] | 0.3846 |
| ES3 Hybrid ensemble with Ours vs Ours single | 46 | KL3 | +0.19 | 0.2644 | 1 | 0.3057 | [-0.17, +0.56] | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | 46 | KL4 | +0.23 | 0.01292 | 1 | 0.02198 | [+0.06, +0.44] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 42 | KL0 | +0.33 | 0.1432 | 1 | 0.1608 | [-0.11, +0.79] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 42 | KL1 | +2.13 | 0.002885 | 0.8942 | 0.005994 | [+0.67, +3.61] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 42 | KL2 | +0.53 | 0.1545 | 1 | 0.1718 | [-0.23, +1.32] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 42 | KL3 | +0.50 | 0.005095 | 1 | 0.01199 | [+0.17, +0.90] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 42 | KL4 | -0.02 | 0.841 | 1 | 0.8511 | [-0.17, +0.16] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 43 | KL0 | +0.33 | 0.1432 | 1 | 0.1588 | [-0.12, +0.77] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 43 | KL1 | +3.09 | 7.896e-05 | 0.02748 | 0.000999 | [+1.47, +4.76] | 0.3846 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 43 | KL2 | +0.51 | 0.08637 | 1 | 0.07892 | [-0.03, +1.12] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 43 | KL3 | +0.98 | 0.0003072 | 0.1048 | 0.000999 | [+0.52, +1.57] | 0.3846 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 43 | KL4 | +0.06 | 0.54 | 1 | 0.5395 | [-0.12, +0.25] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 44 | KL0 | +0.05 | 0.7922 | 1 | 0.7922 | [-0.37, +0.46] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 44 | KL1 | +2.55 | 0.0003232 | 0.1096 | 0.000999 | [+1.07, +3.95] | 0.3846 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 44 | KL2 | +0.60 | 0.07792 | 1 | 0.08891 | [-0.11, +1.27] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 44 | KL3 | +0.60 | 0.0005609 | 0.1874 | 0.001998 | [+0.28, +0.93] | 0.6573 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 44 | KL4 | +0.10 | 0.2126 | 1 | 0.2258 | [-0.05, +0.26] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 45 | KL0 | +0.24 | 0.2772 | 1 | 0.3017 | [-0.21, +0.71] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 45 | KL1 | +0.45 | 0.5281 | 1 | 0.5295 | [-0.95, +1.87] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 45 | KL2 | -0.18 | 0.5645 | 1 | 0.5894 | [-0.84, +0.53] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 45 | KL3 | +0.30 | 0.07002 | 1 | 0.1139 | [-0.03, +0.73] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 45 | KL4 | -0.06 | 0.3532 | 1 | 0.3816 | [-0.20, +0.07] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 46 | KL0 | -0.01 | 0.9708 | 1 | 0.971 | [-0.48, +0.46] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 46 | KL1 | +1.27 | 0.05879 | 1 | 0.06194 | [-0.06, +2.59] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 46 | KL2 | +0.22 | 0.5459 | 1 | 0.5774 | [-0.50, +0.97] | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 46 | KL3 | +0.73 | 0.0003308 | 0.1118 | 0.001998 | [+0.30, +1.14] | 0.6573 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | 46 | KL4 | -0.03 | 0.7181 | 1 | 0.7173 | [-0.17, +0.11] | 1 |

#### Interpretation

The requested scan-level family has **36 DeLong class/seed results** below 0.05 after Holm; these are not patient-cluster adjusted. There are **0 per-seed patient-cluster-bootstrap results** below 0.05 after Holm. With 1,000 resamples, the smallest attainable bootstrap p-value is 0.000999; the first Holm cutoff is 0.05/385 = 0.000130, so this per-seed bootstrap resolution cannot pass the first step. Section 10.5 tests the mean effect across seeds with 10,000 hierarchical bootstrap resamples.

Exact rows and hashes are saved in `paired_tests.csv` and `analysis_manifest.json` under `output/local_ensemble_full_12_candidate_reduced_cpu_20261111/paired_statistics_20261120_ours_3dino_ablation/`.

### 10.5 Does the mean effect across five seeds differ? Hierarchical bootstrap

This analysis estimates the average paired effect across seeds 42-46 while resampling patient clusters and matched seed IDs together. It does not average model probabilities into an ensemble. The family has **88 hypotheses**: 11 contrasts x 8 endpoints (Accuracy, QWK, macro AUC and five KL one-vs-rest AUCs). Compare `Holm-adjusted p (88)` with 0.05; raw p and the 95% interval are not multiplicity-adjusted.

#### Single-model mean-effect tests

| Contrast | Endpoint | Mean A (%) | Mean B (%) | Mean delta +/- SD across seeds (pp) | 95% hierarchical CI (pp) | Raw bootstrap p | Holm-adjusted p (88) |
|---|---|---:|---:|---:|---|---:|---:|
| S1 Ours vs DenseNet MoCo full FT | Accuracy | 67.15 | 66.97 | +0.18 +/- 0.70 | [-1.29, +1.70] | 0.8079 | 1 |
| S1 Ours vs DenseNet MoCo full FT | KL0 AUC | 90.59 | 91.63 | -1.04 +/- 0.31 | [-1.79, -0.32] | 0.005699 | 0.399 |
| S1 Ours vs DenseNet MoCo full FT | KL1 AUC | 73.64 | 73.31 | +0.32 +/- 1.06 | [-1.85, +2.56] | 0.7682 | 1 |
| S1 Ours vs DenseNet MoCo full FT | KL2 AUC | 86.45 | 87.59 | -1.14 +/- 0.39 | [-2.27, -0.03] | 0.0464 | 1 |
| S1 Ours vs DenseNet MoCo full FT | KL3 AUC | 96.29 | 96.01 | +0.28 +/- 0.47 | [-0.39, +0.97] | 0.4034 | 1 |
| S1 Ours vs DenseNet MoCo full FT | KL4 AUC | 99.13 | 99.26 | -0.13 +/- 0.12 | [-0.38, +0.10] | 0.2811 | 1 |
| S1 Ours vs DenseNet MoCo full FT | Macro AUC | 89.22 | 89.56 | -0.34 +/- 0.32 | [-1.01, +0.32] | 0.2944 | 1 |
| S1 Ours vs DenseNet MoCo full FT | QWK | 81.74 | 82.59 | -0.86 +/- 0.61 | [-2.15, +0.40] | 0.1869 | 1 |
| S2 Ours vs 3DINO Adaptformer | Accuracy | 67.15 | 66.10 | +1.05 +/- 0.70 | [-0.26, +2.33] | 0.1065 | 1 |
| S2 Ours vs 3DINO Adaptformer | KL0 AUC | 90.59 | 90.29 | +0.29 +/- 0.59 | [-0.42, +0.95] | 0.3931 | 1 |
| S2 Ours vs 3DINO Adaptformer | KL1 AUC | 73.64 | 73.77 | -0.13 +/- 2.13 | [-2.44, +1.91] | 0.9036 | 1 |
| S2 Ours vs 3DINO Adaptformer | KL2 AUC | 86.45 | 85.80 | +0.65 +/- 0.46 | [-0.13, +1.42] | 0.1003 | 1 |
| S2 Ours vs 3DINO Adaptformer | KL3 AUC | 96.29 | 96.30 | -0.01 +/- 0.42 | [-0.54, +0.51] | 0.9598 | 1 |
| S2 Ours vs 3DINO Adaptformer | KL4 AUC | 99.13 | 99.10 | +0.02 +/- 0.05 | [-0.15, +0.20] | 0.7791 | 1 |
| S2 Ours vs 3DINO Adaptformer | Macro AUC | 89.22 | 89.05 | +0.17 +/- 0.50 | [-0.43, +0.70] | 0.5582 | 1 |
| S2 Ours vs 3DINO Adaptformer | QWK | 81.74 | 80.89 | +0.84 +/- 0.99 | [-0.42, +2.11] | 0.1808 | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | Accuracy | 67.15 | 66.23 | +0.92 +/- 0.54 | [-0.15, +2.01] | 0.09409 | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | KL0 AUC | 90.59 | 90.33 | +0.26 +/- 0.33 | [-0.17, +0.67] | 0.2137 | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | KL1 AUC | 73.64 | 74.05 | -0.42 +/- 1.08 | [-1.85, +0.83] | 0.5196 | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | KL2 AUC | 86.45 | 86.01 | +0.45 +/- 0.42 | [-0.10, +1.05] | 0.1258 | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | KL3 AUC | 96.29 | 96.41 | -0.12 +/- 0.36 | [-0.51, +0.27] | 0.5325 | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | KL4 AUC | 99.13 | 99.18 | -0.05 +/- 0.11 | [-0.19, +0.10] | 0.4554 | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | Macro AUC | 89.22 | 89.20 | +0.02 +/- 0.17 | [-0.30, +0.34] | 0.8755 | 1 |
| S3 Ours vs 3DINO DenseBus weighted sum | QWK | 81.74 | 81.21 | +0.53 +/- 0.61 | [-0.32, +1.44] | 0.2152 | 1 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | Accuracy | 67.15 | 59.51 | +7.64 +/- 1.77 | [+5.40, +9.87] | 9.999e-05 | 0.008799 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | KL0 AUC | 90.59 | 88.10 | +2.49 +/- 0.24 | [+1.55, +3.45] | 9.999e-05 | 0.008799 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | KL1 AUC | 73.64 | 66.53 | +7.11 +/- 1.39 | [+4.75, +9.55] | 9.999e-05 | 0.008799 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | KL2 AUC | 86.45 | 78.93 | +7.52 +/- 0.52 | [+5.98, +9.10] | 9.999e-05 | 0.008799 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | KL3 AUC | 96.29 | 91.65 | +4.64 +/- 0.49 | [+3.43, +5.91] | 9.999e-05 | 0.008799 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | KL4 AUC | 99.13 | 98.67 | +0.46 +/- 0.12 | [+0.10, +0.89] | 0.0265 | 1 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | Macro AUC | 89.22 | 84.78 | +4.44 +/- 0.46 | [+3.66, +5.25] | 9.999e-05 | 0.008799 |
| S4 Ours vs 3DINO DA-VPT B2_c050 | QWK | 81.74 | 72.65 | +9.08 +/- 1.54 | [+7.00, +11.28] | 9.999e-05 | 0.008799 |

#### Ensemble-only mean-effect tests

| Contrast | Endpoint | Mean A (%) | Mean B (%) | Mean delta +/- SD across seeds (pp) | 95% hierarchical CI (pp) | Raw bootstrap p | Holm-adjusted p (88) |
|---|---|---:|---:|---:|---|---:|---:|
| E1 PEFT ensemble with Ours vs without Ours | Accuracy | 67.84 | 67.13 | +0.71 +/- 0.68 | [-0.17, +1.59] | 0.1045 | 1 |
| E1 PEFT ensemble with Ours vs without Ours | KL0 AUC | 90.97 | 90.80 | +0.18 +/- 0.15 | [+0.00, +0.35] | 0.048 | 1 |
| E1 PEFT ensemble with Ours vs without Ours | KL1 AUC | 74.44 | 74.10 | +0.35 +/- 0.50 | [-0.24, +0.91] | 0.2278 | 1 |
| E1 PEFT ensemble with Ours vs without Ours | KL2 AUC | 86.86 | 86.46 | +0.40 +/- 0.17 | [+0.16, +0.66] | 0.0037 | 0.2701 |
| E1 PEFT ensemble with Ours vs without Ours | KL3 AUC | 96.61 | 96.49 | +0.12 +/- 0.16 | [-0.04, +0.31] | 0.1431 | 1 |
| E1 PEFT ensemble with Ours vs without Ours | KL4 AUC | 99.17 | 99.15 | +0.02 +/- 0.02 | [-0.03, +0.06] | 0.4563 | 1 |
| E1 PEFT ensemble with Ours vs without Ours | Macro AUC | 89.61 | 89.40 | +0.21 +/- 0.16 | [+0.04, +0.38] | 0.0158 | 1 |
| E1 PEFT ensemble with Ours vs without Ours | QWK | 82.09 | 81.42 | +0.67 +/- 0.52 | [-0.01, +1.36] | 0.05719 | 1 |
| E2 Hybrid with Ours vs without Ours | Accuracy | 68.29 | 67.65 | +0.64 +/- 0.77 | [-0.40, +1.69] | 0.2233 | 1 |
| E2 Hybrid with Ours vs without Ours | KL0 AUC | 91.82 | 91.83 | -0.01 +/- 0.12 | [-0.30, +0.28] | 0.9437 | 1 |
| E2 Hybrid with Ours vs without Ours | KL1 AUC | 75.21 | 74.28 | +0.93 +/- 0.51 | [-0.03, +1.89] | 0.05809 | 1 |
| E2 Hybrid with Ours vs without Ours | KL2 AUC | 87.93 | 87.93 | -0.00 +/- 0.19 | [-0.47, +0.43] | 0.9893 | 1 |
| E2 Hybrid with Ours vs without Ours | KL3 AUC | 96.63 | 96.35 | +0.28 +/- 0.11 | [+0.06, +0.52] | 0.0161 | 1 |
| E2 Hybrid with Ours vs without Ours | KL4 AUC | 99.27 | 99.29 | -0.02 +/- 0.04 | [-0.11, +0.08] | 0.7309 | 1 |
| E2 Hybrid with Ours vs without Ours | Macro AUC | 90.17 | 89.94 | +0.24 +/- 0.14 | [-0.04, +0.51] | 0.08579 | 1 |
| E2 Hybrid with Ours vs without Ours | QWK | 83.06 | 82.84 | +0.22 +/- 0.34 | [-0.46, +0.88] | 0.5115 | 1 |
| E3 Hybrid with Ours vs FFT ensemble | Accuracy | 68.29 | 67.62 | +0.67 +/- 0.51 | [-0.27, +1.60] | 0.1503 | 1 |
| E3 Hybrid with Ours vs FFT ensemble | KL0 AUC | 91.82 | 91.82 | -0.00 +/- 0.11 | [-0.31, +0.31] | 0.9824 | 1 |
| E3 Hybrid with Ours vs FFT ensemble | KL1 AUC | 75.21 | 74.40 | +0.81 +/- 0.47 | [-0.17, +1.81] | 0.1158 | 1 |
| E3 Hybrid with Ours vs FFT ensemble | KL2 AUC | 87.93 | 87.72 | +0.21 +/- 0.32 | [-0.30, +0.72] | 0.4178 | 1 |
| E3 Hybrid with Ours vs FFT ensemble | KL3 AUC | 96.63 | 96.18 | +0.45 +/- 0.05 | [+0.22, +0.70] | 0.0004 | 0.0312 |
| E3 Hybrid with Ours vs FFT ensemble | KL4 AUC | 99.27 | 99.25 | +0.02 +/- 0.03 | [-0.08, +0.12] | 0.6662 | 1 |
| E3 Hybrid with Ours vs FFT ensemble | Macro AUC | 90.17 | 89.88 | +0.30 +/- 0.17 | [-0.00, +0.60] | 0.05329 | 1 |
| E3 Hybrid with Ours vs FFT ensemble | QWK | 83.06 | 82.85 | +0.20 +/- 0.28 | [-0.45, +0.86] | 0.5273 | 1 |

#### Ensemble-versus-single mean-effect tests

| Contrast | Endpoint | Mean A (%) | Mean B (%) | Mean delta +/- SD across seeds (pp) | 95% hierarchical CI (pp) | Raw bootstrap p | Holm-adjusted p (88) |
|---|---|---:|---:|---:|---|---:|---:|
| ES1 PEFT ensemble with Ours vs Ours single | Accuracy | 67.84 | 67.15 | +0.68 +/- 0.57 | [-0.16, +1.55] | 0.1101 | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | KL0 AUC | 90.97 | 90.59 | +0.38 +/- 0.34 | [-0.01, +0.77] | 0.05549 | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | KL1 AUC | 74.44 | 73.64 | +0.80 +/- 1.42 | [-0.45, +2.36] | 0.2515 | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | KL2 AUC | 86.86 | 86.45 | +0.40 +/- 0.22 | [-0.01, +0.82] | 0.05629 | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | KL3 AUC | 96.61 | 96.29 | +0.32 +/- 0.37 | [-0.00, +0.73] | 0.07889 | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | KL4 AUC | 99.17 | 99.13 | +0.04 +/- 0.02 | [-0.06, +0.14] | 0.3687 | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | Macro AUC | 89.61 | 89.22 | +0.39 +/- 0.37 | [+0.04, +0.79] | 0.041 | 1 |
| ES1 PEFT ensemble with Ours vs Ours single | QWK | 82.09 | 81.74 | +0.35 +/- 0.78 | [-0.54, +1.17] | 0.412 | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | Accuracy | 67.84 | 66.10 | +1.74 +/- 0.65 | [+0.70, +2.84] | 0.0024 | 0.1776 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | KL0 AUC | 90.97 | 90.29 | +0.68 +/- 0.32 | [+0.26, +1.08] | 0.0009999 | 0.07699 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | KL1 AUC | 74.44 | 73.77 | +0.67 +/- 0.85 | [-0.49, +1.83] | 0.2426 | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | KL2 AUC | 86.86 | 85.80 | +1.05 +/- 0.50 | [+0.46, +1.71] | 0.0015 | 0.114 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | KL3 AUC | 96.61 | 96.30 | +0.31 +/- 0.16 | [+0.02, +0.63] | 0.0451 | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | KL4 AUC | 99.17 | 99.10 | +0.07 +/- 0.04 | [-0.05, +0.18] | 0.2481 | 1 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | Macro AUC | 89.61 | 89.05 | +0.56 +/- 0.27 | [+0.22, +0.91] | 0.0015 | 0.114 |
| ES2 PEFT ensemble with Ours vs Adaptformer single | QWK | 82.09 | 80.89 | +1.19 +/- 0.90 | [+0.20, +2.22] | 0.0233 | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | Accuracy | 68.29 | 67.15 | +1.14 +/- 0.47 | [+0.09, +2.23] | 0.0399 | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | KL0 AUC | 91.82 | 90.59 | +1.23 +/- 0.23 | [+0.81, +1.68] | 9.999e-05 | 0.008799 |
| ES3 Hybrid ensemble with Ours vs Ours single | KL1 AUC | 75.21 | 73.64 | +1.57 +/- 1.13 | [+0.12, +3.08] | 0.0382 | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | KL2 AUC | 87.93 | 86.45 | +1.48 +/- 0.20 | [+0.89, +2.09] | 9.999e-05 | 0.008799 |
| ES3 Hybrid ensemble with Ours vs Ours single | KL3 AUC | 96.63 | 96.29 | +0.34 +/- 0.25 | [-0.01, +0.72] | 0.06529 | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | KL4 AUC | 99.27 | 99.13 | +0.14 +/- 0.06 | [+0.01, +0.30] | 0.05359 | 1 |
| ES3 Hybrid ensemble with Ours vs Ours single | Macro AUC | 90.17 | 89.22 | +0.95 +/- 0.23 | [+0.57, +1.34] | 9.999e-05 | 0.008799 |
| ES3 Hybrid ensemble with Ours vs Ours single | QWK | 83.06 | 81.74 | +1.32 +/- 0.47 | [+0.42, +2.23] | 0.006299 | 0.4347 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | Accuracy | 68.29 | 66.97 | +1.32 +/- 0.45 | [+0.24, +2.41] | 0.017 | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | KL0 AUC | 91.82 | 91.63 | +0.19 +/- 0.16 | [-0.21, +0.59] | 0.3637 | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | KL1 AUC | 75.21 | 73.31 | +1.90 +/- 1.05 | [+0.44, +3.40] | 0.0116 | 0.7887 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | KL2 AUC | 87.93 | 87.59 | +0.34 +/- 0.32 | [-0.31, +1.00] | 0.319 | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | KL3 AUC | 96.63 | 96.01 | +0.62 +/- 0.25 | [+0.26, +1.04] | 0.0037 | 0.2701 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | KL4 AUC | 99.27 | 99.26 | +0.01 +/- 0.06 | [-0.12, +0.15] | 0.8667 | 1 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | Macro AUC | 90.17 | 89.56 | +0.61 +/- 0.33 | [+0.17, +1.04] | 0.005299 | 0.3763 |
| ES4 Hybrid ensemble with Ours vs DenseNet single | QWK | 83.06 | 82.59 | +0.46 +/- 0.48 | [-0.39, +1.31] | 0.2887 | 1 |

#### Interpretation

**11 of 88** hierarchical results pass Holm correction:
- **S4 Ours vs 3DINO DA-VPT B2_c050, Accuracy:** mean delta +7.64 pp, 95% CI [+5.40, +9.87], raw p 9.999e-05, Holm p 0.008799.
- **S4 Ours vs 3DINO DA-VPT B2_c050, QWK:** mean delta +9.08 pp, 95% CI [+7.00, +11.28], raw p 9.999e-05, Holm p 0.008799.
- **S4 Ours vs 3DINO DA-VPT B2_c050, Macro AUC:** mean delta +4.44 pp, 95% CI [+3.66, +5.25], raw p 9.999e-05, Holm p 0.008799.
- **S4 Ours vs 3DINO DA-VPT B2_c050, KL0 AUC:** mean delta +2.49 pp, 95% CI [+1.55, +3.45], raw p 9.999e-05, Holm p 0.008799.
- **S4 Ours vs 3DINO DA-VPT B2_c050, KL1 AUC:** mean delta +7.11 pp, 95% CI [+4.75, +9.55], raw p 9.999e-05, Holm p 0.008799.
- **S4 Ours vs 3DINO DA-VPT B2_c050, KL2 AUC:** mean delta +7.52 pp, 95% CI [+5.98, +9.10], raw p 9.999e-05, Holm p 0.008799.
- **S4 Ours vs 3DINO DA-VPT B2_c050, KL3 AUC:** mean delta +4.64 pp, 95% CI [+3.43, +5.91], raw p 9.999e-05, Holm p 0.008799.
- **E3 Hybrid with Ours vs FFT ensemble, KL3 AUC:** mean delta +0.45 pp, 95% CI [+0.22, +0.70], raw p 0.0004, Holm p 0.0312.
- **ES3 Hybrid ensemble with Ours vs Ours single, Macro AUC:** mean delta +0.95 pp, 95% CI [+0.57, +1.34], raw p 9.999e-05, Holm p 0.008799.
- **ES3 Hybrid ensemble with Ours vs Ours single, KL0 AUC:** mean delta +1.23 pp, 95% CI [+0.81, +1.68], raw p 9.999e-05, Holm p 0.008799.
- **ES3 Hybrid ensemble with Ours vs Ours single, KL2 AUC:** mean delta +1.48 pp, 95% CI [+0.89, +2.09], raw p 9.999e-05, Holm p 0.008799.

The new S3 contrast (Ours vs 3DINO DenseBus weighted sum) has no endpoint that passes Holm; for Accuracy the mean difference is +0.92 pp (95% CI -0.15 to +2.01), and for QWK it is +0.53 pp (-0.32 to +1.44).

The new S4 contrast (Ours vs the 3DINO DA-VPT B2_c050 candidate) passes Holm for Accuracy, QWK, macro AUC and KL0-KL3 AUC. The gains are +7.64 pp Accuracy, +9.08 pp QWK and +4.44 pp macro AUC. KL4 AUC is +0.46 pp but does not pass Holm. Interpret S4 as a comparison between the named configurations; causal attribution to DenseBus alone requires confirming from run manifests that all other components and settings match.

These results remain **exploratory** because the representatives and ensembles were selected after test results had been viewed. Holm correction does not remove this selection bias. The bootstrap uses 10,000 replicates (p-value resolution 0.0001); the first Holm cutoff is 0.05/88 = 0.000568. Full results and provenance are in `hierarchical_seed_patient_bootstrap.csv`, `hierarchical_seed_patient_summary.json` and `hierarchical_seed_patient_manifest.json` under `output/local_ensemble_full_12_candidate_reduced_cpu_20261111/paired_statistics_20261120_ours_3dino_ablation/`.

### 10.6 What is still needed for journal-grade inference

Treat the present numbers as an exploratory calculation only. Holm corrects
the declared test family; it does not undo test-set winner selection. The
cluster bootstrap accounts for within-patient sampling dependence, but does not
make post-test selection confirmatory. For a defensible final claim, freeze the
contrasts before evaluation on a new or external test cohort and predeclare
patient-cluster-aware inference for Accuracy, QWK and AUC. Use enough
resamples for the planned Holm family. Keep requested scan-level
McNemar/DeLong results as assumption-labeled screening statistics.

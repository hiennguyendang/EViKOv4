# DA-VPT prompt explainability: pilot and follow-up

Date: 2026-11-20; full-test update: 2026-11-21  
Scope: native 3DINO, five-prompt DA-VPT B2, CLS-only head.  
Status: the 100-case validation pilot and matched patch-token perturbation were completed for B2 seeds 42-46 on 2026-11-20. A full-test prompt–class and attention follow-up was completed on 2026-11-21; it is diagnostic analysis on a previously inspected test split, not independent confirmation.

## 1. What this analysis can establish

The study separates three claims:

1. **Embedding alignment:** whether the five learned prompt queries align with the patient-level features used by B2's Proxy-Anchor objective, and whether each query is closest to its assigned KL class.
2. **Predictive contribution:** whether removing a prompt's access to MHSA key/value tokens changes the prediction, especially for patients in the prompt's assigned class.
3. **Spatial association:** which MRI patches receive attention from each prompt query, and whether perturbing those regions changes the prediction.

The identity prompt-to-class mapping is a training assignment. It does not guarantee that prompt `c` only affects KL`c`, or that an attention map identifies pathology.

## 2. B2 implementation facts that affect interpretation

- There are five independent raw prompts at each of the 24 blocks. They are static learned parameters, not generated from the current MRI.
- At every block, the normalized prompts are prepended to `[CLS, 1000 patch tokens]` and enter joint MHSA. Prompt queries can read image keys; image queries can read prompt keys/values.
- Standard B2 discards prompt outputs after each block. The classifier reads the final CLS token only.
- At the final block, Proxy-Anchor compares each prompt's projected Q with the patient's CLS attention output and the mean of the patient's patch attention outputs. The prompt-class map is identity for five prompts and five grades.
- Consequently, a prompt's attention map is descriptive. The paired prompt intervention below is the direct test of its contribution within the already-trained model.

## 3. Pilot procedure

Use a validation-selected B2 checkpoint and choose 20 validation patients per KL grade by a deterministic path hash. This gives a balanced 100-patient pilot. `--sampling-seed` is separate from the training seed and must stay fixed across model seeds. The pilot used `--sampling-seed 42`. No model weights are updated and no test data are read.

Run the unmodified checkpoint and these paired inference conditions on the same patients:

1. Baseline.
2. Remove each of prompts 0-4 from MHSA key/value access across all 24 blocks.
3. Remove the most similar prompt pair, selected from the mean raw-prompt cosine matrix before examining predictions.
4. Remove all five prompts from MHSA key/value access.

The intervention keeps sequence length fixed but masks the selected prompt key/value columns for every query. Since B2 discards prompt outputs and uses a CLS-only head, this is functionally equivalent for retained tokens to deleting those prompt tokens from MHSA. It does not retrain or modify the checkpoint.

Report overall Accuracy/QWK/AUC/F1, confusion matrix, per-class recall, per-patient prediction changes, true-class logit-margin changes and paired bootstrap intervals. For each prompt, compare the effect on its assigned KL class against the effects on the other four grades. The pilot subset is exploratory; its metric values are not replacements for the official result table.

## 4. Embedding analysis

The script saves:

- raw prompt vectors by layer;
- final-layer prompt Q vectors used by the metric objective;
- patient patch-mean features from the same final-layer attention outputs used by B2;
- cosine similarity of every prompt Q to every validation patient's patch-mean feature;
- the ten nearest validation patients per prompt;
- cosine similarity between each prompt Q and each KL class centroid.

This is retrieval in the representation space used by B2, not pixel-space inversion. A prompt vector cannot be uniquely decoded into an MRI. If retrieval shows stable structure, a later constrained activation-maximization experiment may be added, but any synthetic MRI must be treated as exploratory and compared with real nearest-neighbor cases.

## 5. Spatial attention analysis

The script captures QKV projections at blocks `0, 6, 12, 18, 23`. For each prompt query it computes per-head softmax attention to all keys, then saves:

- prompt-to-patch weights conditional on patch keys, reshaped to a `10x10x10` token grid and averaged across heads;
- the original fraction of attention mass assigned to patch keys before conditional renormalization;
- effective patch count and top-10%-patch mass per prompt, layer and patient.

The conditional maps show the spatial distribution among patches; the separately saved patch mass prevents a diffuse/low-mass map from appearing as strongly focused as a high-mass map. The saved overlays show all three orthogonal MRI planes for representative validation cases. They remain descriptive attention views.

## 6. Matched patch-content intervention

The implemented follow-up fixes the layer to block 23, the B2 final metric-guidance layer. For each validation patient, it selects the prompt assigned to that patient's true KL grade. This is a class-conditional diagnostic intervention: it uses the known label to choose which prompt map to probe; it is not a deployable inference procedure.

The sensitivity sweep replaces the content embeddings of the highest-attention 0.5%, 1%, or 2% of patch tokens (5, 10, or 20 of the 1,000 tokens) with either (a) that patient's mean patch embedding or (b) embeddings from other patch locations in the same MRI (`donor_token`). It compares the same number of low-attention patches and three deterministic random-location sets. Random target positions are sampled outside the union of the highest- and lowest-attention sets at the largest tested size (20 patches); each smaller-size condition takes a prefix of the same random set. In every condition, positional embeddings stay at the target locations, and all comparisons are paired within patient. The donor control reduces the concern that mean replacement alone creates an unusual token, though moving content between anatomical positions is still an intervention. Donor positions are sampled separately without replacement from the same MRI and exclude the target positions. This is token-space analysis, not pixel occlusion.

The original plan reserved one test-set confirmation after the analysis choices were fixed. The full test split was subsequently used for prompt diagnostics on 2026-11-21, so this is not an independent confirmation and further analyses on the same split must be labeled exploratory. Independent confirmation requires an external cohort or a new untouched test set. If there are no expert anatomical ROI labels, describe image regions without claiming that the model localized a lesion.

## 7. Multi-seed stability

Repeat the same frozen analysis for B2 seeds 42-46. Keep the same validation patient subset, layer list, conditions and prompt indexing for every seed. Report each seed separately and summarize patient-paired changes across seeds. Compare prompt-query similarities, prompt-to-centroid rankings, attention-map rank correlation/top-region overlap, per-class ablation effects, and the perturbation sensitivity curves. Do not average prompt vectors across seeds before checking that their roles agree. The current pilot fixes the validation cohort exactly across all five seeds; output metadata records sampling seed 42.

## 8. Code and server invocation

Analysis entrypoint:

```text
code/ensemble/analyze_davpt_prompt_explainability.py
code/ensemble/perturb_davpt_prompt_attention_regions.py
code/ensemble/summarize_davpt_prompt_explainability.py
code/ensemble/summarize_davpt_attention_stability.py
code/ensemble/summarize_davpt_prompt_sensitivity.py
code/ensemble/plot_davpt_prompt_explainability.py
```

Run from the repository root in the approved 20GB server environment after resolving that server's actual CSV, MRI root, pretrained 3DINO path and per-run checkpoint path:

```bash
python code/ensemble/analyze_davpt_prompt_explainability.py \
  --run-dir "$EVK_RUN_DIR" \
  --checkpoint "$EVK_RUN_DIR/best_acc.pt" \
  --csv "$EVK_CSV" \
  --data-root "$EVK_DATA_ROOT" \
  --pretrained "$EVK_DINO" \
  --out-dir "$EVK_ROOT/output/prompt_explainability/davpt_b2_seed42_pilot" \
  --max-per-class 20 \
  --sampling-seed 42 \
  --device cuda
```

Run one seed at a time. The script refuses a non-empty output directory. Pass the validation-selected checkpoint explicitly. Prefer `best_acc.pt`; if only `best.pt` exists, confirm in `meta.json` that `early_stop_metric` is `accuracy` before using it. Keep `--sampling-seed 42` across model seeds.

For a broader validation analysis, use `--max-per-class 0`; estimate runtime on the pilot first. Do not change the official training protocol. This is inference only.

Summarize the five seed directories after both analyses complete. The summarizer verifies the validation sampling seed and exact patient IDs before writing aggregate CSVs; pass one `SEED=DIR` entry per model seed for each analysis family. It refuses to overwrite existing summaries unless `--overwrite` is provided. Example after seeds 42-46 finish:

```bash
python code/ensemble/summarize_davpt_prompt_explainability.py \
  --seed-analysis \
  "42=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed42_pilot_20261120" \
  "43=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed43_fixedval_pilot_20261120" \
  "44=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed44_fixedval_pilot_20261120" \
  "45=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed45_fixedval_pilot_20261120" \
  "46=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed46_fixedval_pilot_20261120" \
  --seed-perturbation \
  "42=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed42_patch_perturbation_pilot_20261120" \
  "43=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed43_patch_perturbation_pilot_20261120" \
  "44=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed44_patch_perturbation_pilot_20261120" \
  "45=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed45_patch_perturbation_pilot_20261120" \
  "46=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed46_patch_perturbation_pilot_20261120" \
  --out-dir "$EVK_ROOT/output/prompt_explainability" \
  --overwrite
```

Summarize the cross-seed attention-map consistency. This checks that every seed has the same patient IDs, labels, layers, and validation sampling seed before comparison:

```bash
python code/ensemble/summarize_davpt_attention_stability.py \
  --seed-analysis \
  "42=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed42_pilot_20261120" \
  "43=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed43_fixedval_pilot_20261120" \
  "44=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed44_fixedval_pilot_20261120" \
  "45=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed45_fixedval_pilot_20261120" \
  "46=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed46_fixedval_pilot_20261120" \
  --out-dir "$EVK_ROOT/output/prompt_explainability/davpt_b2_fixed100_attention_stability"
```

Run the perturbation sensitivity sweep for each seed with a unique empty output directory:

```bash
python code/ensemble/perturb_davpt_prompt_attention_regions.py \
  --run-dir "$EVK_RUN_DIR" --checkpoint "$EVK_CHECKPOINT" \
  --csv "$EVK_CSV" --data-root "$EVK_DATA_ROOT" --pretrained "$EVK_DINO" \
  --out-dir "$EVK_ROOT/output/prompt_explainability/davpt_b2_seed42_sensitivity" \
  --max-per-class 20 --sampling-seed 42 --layer 23 \
  --top-fractions 0.005 0.01 0.02 \
  --replacement-modes mean donor_token \
  --random-repeats 3 --intervention-batch-size 2 --device cuda
```

Summarize the five sensitivity directories after they finish:

```bash
python code/ensemble/summarize_davpt_prompt_sensitivity.py \
  --seed-dir \
  "42=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed42_sensitivity" \
  "43=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed43_sensitivity" \
  "44=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed44_sensitivity" \
  "45=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed45_sensitivity" \
  "46=$EVK_ROOT/output/prompt_explainability/davpt_b2_seed46_sensitivity" \
  --out-dir "$EVK_ROOT/output/prompt_explainability/davpt_b2_fixed100_sensitivity"
```

Generate the standalone summary figure from the aggregate CSVs:

```bash
python code/ensemble/plot_davpt_prompt_explainability.py \
  --sensitivity-summary "$EVK_ROOT/output/prompt_explainability/davpt_b2_fixed100_sensitivity/attention_sensitivity_multiseed_summary.csv" \
  --attention-pairs "$EVK_ROOT/output/prompt_explainability/davpt_b2_fixed100_attention_stability/attention_stability_pairs.csv" \
  --out-dir "$EVK_ROOT/output/prompt_explainability/davpt_b2_fixed100_sensitivity"
```

## 9. Required artifacts

Each seed's analysis directory should contain:

- `paired_prompt_ablation_summary.csv` and `paired_prompt_ablation_cases.csv`
- `prompt_embeddings_and_retrieval.npz`, `prompt_embedding_nearest_cases.csv`, and `prompt_class_centroid_similarity.csv`
- `prompt_patch_attention.npz` and `prompt_attention_concentration.csv`
- `prompt_attention_overlays/kl*_block*_prompt_attention.png` (three MRI planes per prompt and selected layer)
- `analysis_metadata.json` with checkpoint/data/pretrained hashes and analysis settings
- For each perturbation sweep: `patch_perturbation_cases.csv`, `patch_perturbation_summary.csv`, and `patch_perturbation_metadata.json`

The cross-seed output directories should contain:

- Attention stability: `attention_stability_pairs.csv`, `attention_stability_summary.csv`, and `attention_stability_metadata.json`
- Sensitivity aggregate: `attention_sensitivity_multiseed_summary.csv`, `attention_sensitivity_multiseed_accuracy.csv`, and `attention_sensitivity_metadata.json`
- Figure files: `davpt_b2_prompt_explainability_sensitivity.png` and `.pdf`

## 10. Local data, checkpoints, and primary outputs

The discovered checkpoint bundle is `checkpoints/13. 3DINO + DenseBus Weighted Sum + DA-VPT/seed42-46/`. Each seed has `best.pt` and `meta.json`; all five metadata files confirm weighted-sum DenseBus, five raw DA-VPT prompts, B2 (`ml_beta=ml_lambda=0.05`, `ml_last_n=1`), CLS-only head, and validation-accuracy early stopping. The seed-42 checkpoint is epoch 27. The local CSV SHA256 is `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`, matching the validated R1 dataset. The local analysis used `data/SAG_3D_DESS_v2_full/MRI_Numpy/`, `pretrained/3dino_vit_weights.pth`, and an RTX 4060 Laptop GPU with 8 GB VRAM.

Primary, common-cohort outputs:

- Seed 42: `output/prompt_explainability/davpt_b2_seed42_pilot_20261120/`
- Seeds 43-46: `output/prompt_explainability/davpt_b2_seed{43,44,45,46}_fixedval_pilot_20261120/`
- Initial 1% perturbation outputs (mean replacement): `output/prompt_explainability/davpt_b2_seed{42,43,44,45,46}_patch_perturbation_pilot_20261120/`
- Sensitivity outputs (0.5%, 1%, 2%; mean and donor-token): `output/prompt_explainability/davpt_b2_seed{42,43,44,45,46}_sensitivity_20261120/`
- Attention stability aggregate: `output/prompt_explainability/davpt_b2_fixed100_attention_stability_20261120/`
- Sensitivity aggregate: `output/prompt_explainability/davpt_b2_fixed100_sensitivity_20261120/`
- Multi-seed ablation/embedding summary CSVs: `output/prompt_explainability/davpt_b2_fixed100_multiseed_*.csv`

The first seed-43-to-46 pilot attempt used the training seed to choose validation patients. Those folders end in `_pilot_20261120` without `fixedval`; do not use them for cross-seed aggregation. The corrected runs use sampling seed 42, the same as seed 42, and have identical patient IDs.

The original pilot scripts read validation data and did not update model weights or official result tables. The 100 pilot cases also participated in validation checkpoint selection, so those results are exploratory. A separate full-test follow-up was run on 2026-11-21 after the checkpoints had already been selected by validation Accuracy. That follow-up also made no model or checkpoint changes and did not update the official result table; because the test split is now used for prompt diagnostics as well as prior model evaluation, it is no longer an untouched holdout for new claims.

## 11. Findings from the 100-case balanced validation pilot

### Prompt embeddings

- For every seed, each prompt's closest validation class centroid was its assigned KL grade: 25/25 prompt-seed comparisons.
- Across the five seeds, the assigned grade appeared among the ten nearest validation patients in 205/250 slots (82%; chance under balanced five-class retrieval is 20%). Prompt 0 had 45/50 matches, prompt 1 had 35/50, prompt 2 had 42/50, prompt 3 had 38/50, and prompt 4 had 45/50.
- This supports class-structured alignment in the Proxy-Anchor feature space. It is retrieval, not pixel-space inversion, and does not show that a prompt contains a human-readable concept.

### Removing prompt access to MHSA

The baseline pilot accuracy averaged 64.0% across seeds (seed SD 4.1 percentage points; range 59-69%). This is not an official model result: it is a 100-case balanced validation subset.

| Intervention | Mean accuracy change vs baseline | Across-seed range | Mean fraction of predictions changed |
|---|---:|---:|---:|
| Remove prompt 0 | -0.4 pp | -2 to +1 pp | 1.0% |
| Remove prompt 1 | +0.6 pp | 0 to +1 pp | 0.8% |
| Remove prompt 2 | -0.2 pp | -1 to +1 pp | 0.8% |
| Remove prompt 3 | +0.6 pp | -1 to +2 pp | 1.8% |
| Remove prompt 4 | -0.8 pp | -3 to +2 pp | 2.0% |
| Remove all five | approximately 0 pp | -3 to +4 pp | 3.6% |

No single prompt showed a stable accuracy benefit for its assigned class. Across five seeds, removing prompts 0, 1 and 4 changed assigned-class accuracy by exactly 0 pp; prompt 2 averaged -1 pp (range -5 to 0 pp); prompt 3 averaged approximately 0 pp (range -5 to +5 pp). The per-seed paired bootstrap intervals and class-level rows are in the CSV artifacts. The accuracy effects are small and vary by seed; do not infer that a prompt is unnecessary from this pilot alone.

### Attention-map stability between seeds

Attention-map consistency was computed pairwise over all 10 seed pairs, the same 100 validation patients, five prompts, and blocks 0, 6, 12, 18, and 23. The reported means are descriptive summaries across patient/prompt/seed-pair combinations; those combinations are correlated and are not independent samples.

| Block | Mean Spearman rank correlation | Mean top-1% overlap fraction | Mean top-5% overlap fraction | Mean top-10% overlap fraction |
|---:|---:|---:|---:|---:|
| 0 | 0.500 | 0.343 | 0.410 | 0.419 |
| 6 | 0.211 | 0.137 | 0.223 | 0.280 |
| 12 | 0.229 | 0.120 | 0.203 | 0.255 |
| 18 | 0.515 | 0.136 | 0.257 | 0.352 |
| 23 | 0.601 | 0.262 | 0.473 | 0.546 |

At the final block 23, when comparing each patient's assigned prompt, the average rank correlation was 0.623 and top-10% overlap fraction was 0.563. The final prompt maps are more repeatable across seeds than the mid-network maps, but overlap is still partial; do not describe a single map as a seed-invariant anatomical explanation. The top-1% metric corresponds to 10 patches, and its overlap fraction is the shared count divided by 10.

### Attention and matched patch-token intervention

The sweep replaced 5, 10, or 20 of 1,000 patch-content embeddings at block 23. For each size and replacement mode, the table gives the average across five seeds of the paired true-class margin difference, **high-attention replacement minus random-location replacement**. Negative values mean replacing high-attention locations reduced the margin more than replacing random locations.

| True KL / assigned prompt | Replaced patches | Mean replacement margin change | Donor-token replacement margin change | Direction across seeds |
|---|---:|---:|---:|---|
| KL0 | 5 | +0.059 | +0.055 | Positive in 5/5 for mean; 4/5 for donor |
| KL0 | 10 | +0.080 | +0.080 | Positive in 5/5 for both |
| KL0 | 20 | +0.099 | +0.119 | Positive in 5/5 for both |
| KL1 | 5 | -0.027 | -0.039 | Negative in 4/5 for both |
| KL1 | 10 | -0.039 | -0.039 | Negative in 4/5 for both |
| KL1 | 20 | -0.072 | -0.063 | Negative in 3/5 for mean; 4/5 for donor |
| KL2 | 5 | -0.236 | -0.231 | Negative in 5/5 for both |
| KL2 | 10 | -0.389 | -0.364 | Negative in 5/5 for both |
| KL2 | 20 | -0.775 | -0.668 | Negative in 5/5 for both |
| KL3 | 5 | -0.279 | -0.149 | Negative in 5/5 for mean; 4/5 for donor |
| KL3 | 10 | -0.587 | -0.323 | Negative in 5/5 for both |
| KL3 | 20 | -1.098 | -0.778 | Negative in 5/5 for both |
| KL4 | 5 | -0.160 | -0.095 | Negative in 4/5 for both |
| KL4 | 10 | -0.264 | -0.146 | Negative in 4/5 for mean; 5/5 for donor |
| KL4 | 20 | -0.585 | -0.446 | Negative in 4/5 for mean; 5/5 for donor |

The high-attention versus random margin effect grows in magnitude with the number of replaced patches for KL2 and KL3, under both replacement rules. At 20 patches, the effect is negative in every seed for both KL2 and KL3; each seed's patient-bootstrap interval excluded zero in 4-5 seeds depending on class and mode. Donor-token replacement produces smaller effects than mean replacement for KL3/KL4, but the KL2/KL3 pattern persists, so the earlier result is not explained only by replacing tokens with the same mean vector.

Accuracy follows the same pattern for KL2/KL3: at 20 patches, high-attention replacement reduced accuracy relative to random locations in all five seeds, for both replacement modes. KL0 accuracy was largely unchanged. KL1 has low baseline recall in this cohort and noisy effects; do not treat its margin direction as a robust class-specific result.

This supports the narrower claim that final-layer high-attention patch content contributes more to the assigned prompt's true-class score for KL2/KL3 than matched random patch content does. The intervention uses the true label to select a prompt, and it perturbs learned patch tokens rather than MRI voxels. It does not prove that these tokens correspond to lesions or that the network localizes pathology. The donor-token control moves image content between patch positions, so it also changes content-position correspondence.

The attention overlays are in each seed's `prompt_attention_overlays/` folder. They show prompt-dependent attention distributions over the knee volume; describe image regions anatomically only with appropriate expert ROI validation. The current analysis did not use test data or expert masks.

### Current interpretation and next experiment

The evidence is mixed in a useful way: B2 prompt queries consistently align with their assigned KL class in the learned feature space, but deleting one prompt from MHSA rarely changes its own class accuracy. At the same time, replacing the final-layer high-attention patch content is more damaging than random replacement for KL2 and KL3 on this pilot. This suggests class-aligned prompts can select useful image evidence without being individually necessary for the final decision; the model may have redundant routes through other prompts, CLS, and patch tokens.

The requested attention-stability and perturbation-sensitivity experiments are complete. The full test split has now also been used for prompt–class alignment, prompt ablation, and attention stability. Do not describe a further analysis of this same split as an independent test confirmation. The next useful evidence would come from an external cohort or a new untouched test set, with the analysis fixed in advance. If expert anatomical/pathology ROI masks become available, add ROI overlap or lesion-specific perturbations; without them, restrict claims to model-representation dependence.

## 12. Full-test prompt–class follow-up (2026-11-21)

### Scope and provenance

The follow-up covers all **1,636 test examinations** with the validated R1 CSV (SHA256 `b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`). Class counts are KL0 `636`, KL1 `296`, KL2 `440`, KL3 `214`, KL4 `50`. It uses the validation-selected `best.pt` checkpoint for each B2 seed `42–46`; no checkpoint, threshold, or prompt mapping was chosen from test results. The five seeds use the same test IDs and labels. Inference is deterministic under R1 evaluation transforms; evaluation workers were `0` for seed 42, `2` for seed 43, and `4` for seeds 44–46.

The split had already been used for model evaluation and exploratory configuration comparisons, so these are full-cohort diagnostic measurements on a previously inspected test set, not a fresh independent confirmation. For this analysis the checkpoints themselves are fixed validation-selected `best.pt` files; that does not undo prior exposure of the test split during project-level screening. Prompt/class assignment follows B2's fixed identity map: prompt index `c` is assigned to KL`c`.

### Measures that directly connect a prompt to its assigned class

1. **Patient-level cosine selectivity.** For each test case, compare each final-layer Proxy-Anchor prompt query with the patient's mean patch feature. Report the assigned-class cosine minus the mean cosine to the other four classes, one-vs-rest AUROC and average precision (AP). This tests whether a prompt score ranks patients of its assigned class above other grades.
2. **Prompt-score confusion.** Choose the highest-cosine prompt for each case and compare its index with the true KL grade. This tests whether identity-assigned prompt scores select the corresponding grade, and reveals ordinal confusions.
3. **Alignment-to-classifier association.** Within each true grade, correlate the assigned prompt's cosine margin over its hardest competing prompt with the classifier's baseline true-class logit margin. This checks whether class alignment tracks the classifier's decision strength on individual cases.
4. **Paired prompt intervention.** Mask one prompt's key/value column in every MHSA block, without retraining. Compare its effect on its assigned grade with the mean effect of removing the other four prompts. This asks whether the assigned prompt has a class-specific functional contribution in this trained network.
5. **Class-conditioned attention distribution.** At block 23, compare the assigned prompt's share of attention mass on its top 10% of patch keys with the mean for the other prompts on the same patients. This measures whether the assigned prompt uses a different spatial concentration pattern. It does not identify anatomy or pathology.

### Feature-space alignment

| Assigned prompt / KL | Assigned-minus-other cosine | One-vs-rest AUROC | AP |
|---:|---:|---:|---:|
| 0 | 0.158 | 0.906 | 0.840 |
| 1 | 0.048 | 0.741 | 0.338 |
| 2 | 0.100 | 0.864 | 0.716 |
| 3 | 0.303 | 0.965 | 0.788 |
| 4 | 0.397 | 0.992 | 0.801 |

The prompt scores carry class information for every grade, but the strength is uneven. KL0, KL2, KL3, and KL4 are separated well by one-vs-rest ranking. KL1 is the weakest: its AP is `0.338` and its assigned-minus-other cosine gap is `0.048`.

The argmax-prompt recall and the complete row-normalized prompt-score confusion matrix are:

| True KL | Prompt 0 | Prompt 1 | Prompt 2 | Prompt 3 | Prompt 4 | Correct prompt |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.928 | 0.044 | 0.027 | 0.000 | 0.000 | 0.928 |
| 1 | 0.641 | 0.153 | 0.204 | 0.002 | 0.000 | 0.153 |
| 2 | 0.214 | 0.104 | 0.624 | 0.058 | 0.000 | 0.624 |
| 3 | 0.001 | 0.019 | 0.255 | 0.664 | 0.062 | 0.664 |
| 4 | 0.000 | 0.000 | 0.004 | 0.316 | 0.680 | 0.680 |

The clearest ambiguity is KL1: `64.1%` of KL1 cases have prompt 0 as their highest-scoring prompt and `20.4%` have prompt 2; only `15.3%` select prompt 1. KL3/KL4 also show adjacent-grade competition, with KL3 often selecting prompt 2 and KL4 prompt 3. These are prompt-score assignments, not the model's predicted KL confusion matrix.

### Relation to the classifier's decision strength

Across seeds, the per-grade Spearman correlation between the assigned-minus-hardest-other prompt cosine and baseline true-class logit margin is:

| True KL | Test cases | Mean Spearman rho | Range across seeds |
|---:|---:|---:|---:|
| 0 | 636 | 0.949 | 0.938–0.966 |
| 1 | 296 | 0.853 | 0.781–0.929 |
| 2 | 440 | 0.915 | 0.904–0.927 |
| 3 | 214 | 0.940 | 0.931–0.959 |
| 4 | 50 | 0.911 | 0.882–0.954 |

Within each grade, cases whose assigned prompt is more separated from competing prompts tend to have a larger classifier margin for the true grade. This is a strong association in the trained representation, especially for KL0/KL2/KL3; it is not independent evidence because prompt queries, patch features, CLS features, and the classifier all come from the same model and share the frozen backbone.

### Does removing the assigned prompt selectively hurt its class?

The first comparison is the per-grade Accuracy change after removing that grade's assigned prompt, relative to the unablated model:

| True KL / removed prompt | Mean Accuracy change | Mean true-class margin change | Test cases |
|---:|---:|---:|---:|
| 0 | +0.25 pp | +0.0046 | 636 |
| 1 | −0.61 pp | −0.0048 | 296 |
| 2 | −0.09 pp | −0.0052 | 440 |
| 3 | +0.09 pp | −0.0021 | 214 |
| 4 | +0.80 pp | +0.0201 | 50 |

The more direct class-specific contrast is the assigned-prompt removal effect minus the mean effect of removing the other four prompts. Positive margin values mean removing the assigned prompt changes that class's margin more positively than removing a nonassigned prompt; they are not a measure of performance gain. The sign is not consistent across seeds:

| True KL | Mean matched-minus-other margin effect | Seeds with positive sign |
|---:|---:|---:|
| 0 | +0.0095 | 3/5 |
| 1 | −0.0119 | 1/5 |
| 2 | −0.0016 | 2/5 |
| 3 | +0.0037 | 3/5 |
| 4 | +0.0167 | 4/5 |

For every grade, the five seed-level point estimates span both sides of zero. The corresponding Accuracy-specificity means are `+0.22`, `−0.96`, `+0.07`, `+0.33`, and `−0.20` percentage points for KL0–KL4; these contrasts also vary in direction across seeds. KL4 has only 50 cases, so its Accuracy changes are especially coarse. The prompt ablation therefore does not establish a stable, uniquely necessary class-specific prompt, even though the feature-space alignment is clear.

### Attention patterns and stability

At block 23, the assigned prompt's top-10%-patch conditional attention mass minus the mean of the other four prompts is:

| True KL | Difference in top-10% mass | Direction across seeds |
|---:|---:|---:|
| 0 | −0.038 | lower in 4/5 |
| 1 | +0.122 | higher in 5/5 |
| 2 | +0.153 | higher in 5/5 |
| 3 | −0.094 | lower in 5/5 |
| 4 | −0.167 | lower in 5/5 |

This suggests class-dependent attention concentration: assigned prompts are more concentrated for KL1/KL2 and less concentrated for KL3/KL4 in this representation. KL0 has no stable direction. Because the maps are normalized conditionally over patch keys, this does not mean the prompt gives those patches more total attention, and it does not say what anatomy the patches contain.

Across the 10 seed pairs, all test patients, prompts, and patch-key maps, block-23 attention rank correlation averages `0.598`; top-10% overlap fraction averages `0.549`. For assigned prompts only, these are `0.618` and `0.561`. At blocks 6 and 12, rank correlation is only `0.214` and `0.230`, respectively. The final block is more repeatable across seeds than the middle blocks, while overlap remains partial. Patients, prompts, layers, and seed pairs are correlated observations; these values are descriptive, not independent-sample confidence intervals.

### Conclusion and limits

The strongest evidence for prompt–class relation is **feature-space selectivity plus patient-level tracking of the classifier's true-class margin**. The confusion pattern identifies KL1 as a weakly separated grade and shows ordinal competition around KL1/KL2 and KL3/KL4. Attention concentration also differs by assigned class, but remains descriptive. The prompt-removal intervention does not show a stable matched-class performance penalty across seeds.

Do not claim that prompts are human-readable, that their attention maps identify lesions, or that the prompt-to-class mapping is causally exclusive. The full test split has now been examined for these diagnostics; any independent confirmation requires an external cohort or a new untouched test set. These analyses did not alter checkpoints, training protocol, or the official result table.

### Full-test artifacts

- Per-seed outputs: `output/prompt_explainability/davpt_b2_fulltest_seed{42,43,44,45,46}_20261121/`.
- Per-seed prompt–class and ablation summary tables: `output/prompt_explainability/davpt_b2_fulltest_multiseed_summary_20261121/`.
- New derived metrics: `prompt_alignment_vs_classifier_margin_{by_seed,across_seeds}.csv` and `prompt_attention_class_contrast_block23_{by_seed,across_seeds}.csv` in the summary directory.
- Cross-seed attention stability: `output/prompt_explainability/davpt_b2_fulltest_attention_stability_20261121/`.
- Summary figure: `output/prompt_explainability/davpt_b2_fulltest_multiseed_summary_20261121/davpt_b2_fulltest_prompt_class_relation.png` and `.pdf`.
- Main scripts: `code/ensemble/analyze_davpt_prompt_explainability.py`, `code/ensemble/summarize_davpt_prompt_test_relation.py`, and `code/ensemble/summarize_davpt_attention_stability.py`.
- `summary_metadata.json` records the validation-selected checkpoint hashes, pretrained and CSV hashes, all 1,636 sample IDs per seed, prompt mapping, evaluation split, and interpretation limits.

# EViKO paper handoff

## Fixed scope

- Keep the title and author entries in `main.tex` unchanged.
- Use `latex_dacn` as the source of the paper's research logic, model details, and reported results. Do not import internal run labels or local directory structure into the manuscript.
- The primary model is EViKO with weighted-sum DenseBus and DA-VPT-inspired metric-guided prompts. Mention DenseBus concatenation only in the direct ablation comparison.
- Describe the prompts as five learned, KL-associated deep prompts with metric guidance, not as context-aware or image-generated prompts. The design assigns input-dependent local 3D refinement to the adapters and class-level semantic guidance to prompts; motivate this division by the moderate, imbalanced cohort and the added generator pathway a dynamic prompt design would require.
- Use the names **DenseNet-121**, **ResNet-18**, and **Convpass** consistently.
- Do not claim clinical validation, external generalization, universal ViT superiority, or causal contribution from fitted ensemble weights.

## Report-aligned paper contributions

1. **Method:** EViKO adapts frozen 3DINO with pre-attention channel and post-attention spatial 3D CNN adapters, separate weighted-sum DenseBus pathways, and five KL-associated deep prompts with Proxy-Anchor-style metric guidance.
2. **Comparative evidence:** establish MRI-domain CNN references by pretraining DenseNet-121 and ResNet-18 on unlabeled training volumes with a MoCo v2-style objective, then fully fine-tuning them. Compare EViKO over five seeds with these references, 3DINO full fine-tuning, and PEFT baselines. MoCo is a baseline-construction protocol, not a newly proposed algorithm.
3. **Exploratory analysis:** test cross-family prediction complementarity with voting and meta-learners across nine candidate learners. Report the observed ensemble result and paired uncertainty; do not claim that ensemble learning or the inclusion of EViKO reliably improves performance.

The paper's introduction should follow the report's three contribution categories: EViKO's hybrid PEFT method; MRI-domain MoCo pretraining as a way to construct CNN comparators and support a multi-seed comparison; and the ensemble study as an empirical analysis of cross-family error complementarity. Do not present MoCo or the ensemble protocol as a new algorithm. Keep the 2D-to-3D ViT-L/16 transfer in supplementary Appendix C.

The 2D-to-3D ViT-L/16 transfer is supplementary feasibility evidence, as in the report's appendix. It uses RGB filter aggregation, normalized Gaussian depth inflation, and positional-grid interpolation. Its seed-42 measurements show input compatibility only; they do not prove preservation of the pretrained 2D representation.

## Core evidence

- The cohort contains 8,149 OAI-derived DESS volumes, split by patient into train/validation/test sets of 5,698/815/1,636. Input size is $120\times160\times160$; train counts for KL0--KL4 are 2,265/1,036/1,494/736/167.
- EViKO across seeds 42--46: Accuracy $67.16\pm0.54\%$, QWK $81.76\pm0.37\%$, macro AUC $89.22\pm0.34\%$, and 2.92M trainable parameters. KL1 recall is $15.47\pm2.45\%$.
- DenseNet-121 MoCo v2 full fine-tuning: Accuracy $66.97\pm0.58\%$, QWK $82.60\pm0.61\%$, macro AUC $89.56\pm0.36\%$. It has higher mean QWK and macro AUC than EViKO. The CNN checkpoint from MoCo seed 42 is shared across downstream seeds 42--46.
- DenseBus concatenation has slightly higher mean Accuracy/QWK/AUC than weighted sum, with 0.59M more trainable parameters and 0.35GB more peak memory. The paper frames weighted sum as a compactness--performance trade-off.
- The hybrid soft-mean recipe (DenseNet-121 + ResNet-18 + Adaptformer + EViKO) gives $68.29\pm0.49\%$ Accuracy, $83.06\pm0.21\%$ QWK, and $90.17\pm0.12\%$ macro AUC. Its paired Accuracy contrast with the full-fine-tuning ensemble has a 95% CI containing zero.
- Additional LoRA, SSF, and EVP results belong in the appendix, not the primary single-model table. Adaptformer--DA-VPT and Convpass--DA-VPT controls and paired bootstrap contrasts are also supplementary.

## Ensemble accounting and caveats

- The ensemble artifact manifest and the report's study flow define nine candidates: four full-fine-tuning learners (MoCo-pretrained DenseNet-121 and ResNet-18, 3DINO, and ImageNet-21k ViT-L/16), four 3DINO PEFT methods (Adaptformer, Convpass, DVPT, DA-VPT), and EViKO. The Vietnamese report's methods table still lists eight and should not be used to override the completed experiment manifest.
- Nine learners produce 502 subsets of size at least two. With eight methods, this is 4,016 subset--method configurations. Five overlapping pools retain up to 80 validation-ranked recipes each using patient-grouped stratified four-fold CV repeated five times; deduplication leaves 305 recipes for test evaluation. Do not use the stale 247/1,976 count or the evaluation-chapter arithmetic `1,964`.
- Treat displayed ensemble results as exploratory; intervals are paired by subject and seed, unadjusted across contrasts.
- A mean weight of $0.447\pm0.196$ for EViKO is specific to one validation-fitted weighted PEFT recipe and is not a causal attribution.

## Paper structure and checks

- Main narrative: motivation and EViKO; related work; method and cohort; experimental protocol; single-model, ablation, class-wise, and ensemble results; discussion and limitations.
- Appendix A: supplementary PEFT baselines, adapter--prompt controls, and fitted ensemble weights. Appendix B: paired bootstrap contrasts. Appendix C: 2D-to-3D ViT-L/16 feasibility pilot.
- Build with `powershell -ExecutionPolicy Bypass -File .\latex_paper\build_paper.ps1`. Build artifacts belong in `latex_paper/build/`; preserve the existing build-script behavior.
- Render and visually inspect the latest PDF. Check table/figure placement, equation overflow, citation/reference resolution, and the supplemental appendix labels.

## 2026-12-01 Confusion-matrix figure refresh

- The paper's Results section includes the five-seed EViKO confusion matrix only; it does not include DenseNet-121 or ensemble confusion matrices. Updated `figures/eviko_confusion_mean_seed42_46.png` to the report's fixed 0--100% row-normalized color scale with per-grade `n=` labels.
- Rebuilt the 13-page paper under `latex_paper/build/` and visually checked the updated figure on page 7. No additional confusion-matrix figures were added.

## Submission evidence still needed

- Verify secondary-use/ethics determination and consent wording.
- Confirm MoCo run metadata and compute provenance; the manuscript reports only values documented in the report.
- Complete software/repository, funding, competing-interest, AI-use, and other venue declarations.
- External validation and repeated-seed ViT-L/16 transfer remain future evidence needs.

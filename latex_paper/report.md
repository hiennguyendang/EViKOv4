# EViKO paper handoff

## Current writing direction

- Manuscript title remains: “EViKO: An Efficient Adaptive Vision Transformer for MRI-Based Knee Osteoarthritis Grading with CNN Adapters and Distribution-Aware Visual Prompt Tuning.”
- The core paper emphasizes weighted-sum DenseBus as the primary design. DenseBus concatenation appears only as a direct result-table comparison and in the corresponding compactness/performance discussion.
- The Introduction follows this narrative: (1) KL labels and MRI are related but different views; (2) MRI adds volumetric context but raises modeling and compute demands; (3) adapting large 2D/3D ViTs is nontrivial; (4) define the PEFT gap and EViKO design; (5) motivate 2D-to-3D transfer and ensemble complementarity; (6) state contributions and limits.
- The abstract is a single paragraph structured as problem, method, evidence, and qualification, matching the manuscript template.
- The paper template is set to Wiley `STIX2COL` (two columns); full-model diagrams and wide result tables use double-column floats.
- The thesis report uses the `unsrtnat` bibliography style, with bibliography placed after appendices so numeric citations and reference-list order follow first appearance throughout the document.

## Evidence carried into the manuscript

- Dataset size and split: 8,149 volumes; train 5,698, validation 815, test 1,636. Training KL counts: 2,265 / 1,036 / 1,494 / 736 / 167 for grades 0--4.
- Primary 3DINO EViKO, five seeds: Accuracy 67.16 +/- 0.54%, QWK 81.76 +/- 0.37%, macro AUC 89.22 +/- 0.34%, 2,919,637 trainable parameters.
- CNN baselines: DenseNet-121 66.97 +/- 0.58% accuracy; ResNet-18 66.70 +/- 0.64%.
- ViT-L/16 ImageNet-21k transfer results are seed-42 pilots only.
- Ensemble search: nine learners, 502 eligible subsets, eight methods, 4,016 configurations. Validation shortlists are followed by test evaluation. In the manuscripts, report the selected result without discussing test-based ranking.
- The ensemble CV uses patient-grouped stratified four-fold splits repeated five times, as implemented in the full-pool search code.

## Do not invent; complete before submission

- Cohort source, recruitment dates, patient demographics, ethics approval/consent wording, and data-access statement.
- Compute hardware/software and exact CNN MoCo pretraining provenance.
- Audited checkpoint-matched per-class metrics, confusion matrix, and learning curves.
- Public repository URL/commit, checkpoint availability, author declarations, funding, and acknowledgements.
- Multi-seed ViT-L/16 results and independent/external validation are not available in the current evidence snapshot.

## Build

Use `build_paper.ps1` from PowerShell. The Wiley class loads `fontspec`, so XeLaTeX is required. Build products belong in `build/`; do not edit `overleaf/`, which is a separate VERA manuscript. The bundled class still reports nonfatal incomplete-conditional and box warnings; its PDF output was visually reviewed, and the vendor class was left unchanged because an attempted local conditional repair caused a LaTeX extra-conditional error.

## Abbreviation and terminology policy

- Expand each abbreviation at its first prose use in each manuscript. In the Vietnamese report, give the Vietnamese term first, then `(ABBR - Full English term)`; in the English paper, use `Full English term (ABBR)`.
- Keep the approved titles unchanged; place their abbreviation expansions at the first prose use in the abstract. Treat document titles and metadata as fixed, and do not invent expansions for proper model names such as EViKO, 3DINO, or DenseBus.
- In the Vietnamese report, distinguish the two meanings of `MAE`: `Masked Autoencoder` in the self-supervised-learning section and `Mean Absolute Error` when it is introduced as an evaluation metric.
- Preserve the user's preferred expansion `Distribution-Aware Visual Prompt Tuning (DA-VPT)` for this work.
- In experiment descriptions, result prose, tables, and ensemble members, call
  the evaluated CNN baselines **DenseNet-121** and **ResNet-18**. Reserve
  unnumbered DenseNet/ResNet for architecture-family discussion or citations
  to the original methods. The Vietnamese report Introduction and both
  abstracts are protected from edits unless the user explicitly reopens them.
- The report and paper remain separate template projects. Keep their scientific
  narrative, terminology, and reported evidence aligned without combining the
  source trees.

## 2026-11-16 synchronization note

- Translated the current user-edited Vietnamese Introduction rationale and
  contributions into `contents/1-introduction.tex`; the Vietnamese source was
  left untouched. Added the matching WHO 2023 bibliography record used by that
  translation.
- Standardized evaluated CNN model names to DenseNet-121 and ResNet-18 in
  methods, experimental descriptions, result prose, and result tables in both
  LaTeX projects. Architecture-family references remain generic by design.

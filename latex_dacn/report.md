# Handover notes for the EViKO specialized-project report

Last updated: 2026-11-16

This file is the working memory for future report-writing sessions. It records
the user's preferences, current interpretation, verified experiment scope, and
open issues. It is not part of the rendered thesis.

## Report status and writing rules

- The report follows `latex_dacn/sample_template` and the three reports in
  `latex_dacn/sample_report`.
- Build intermediates belong in `latex_dacn/build/`; the directory is ignored
  by Git. The final PDF is `latex_dacn/main.pdf`.
- The current report draft is in Vietnamese. Use clear academic wording and
  explain research terms when first introduced. Avoid project-only run labels,
  server paths, and source-tree details in the thesis.
- Do not cite or list `docs/paper/EViKO.pdf` or
  `docs/paper/GAViKO_2_columns.pdf`. They describe discontinued predecessor
  directions. Their relevant primary references were audited against
  Crossref; see `refs/REFERENCE_AUDIT.md`.
- Unknown measurements should remain `--`. Use explicit figure/table
  placeholders until approved images or audited measurements are available.
- Report mean and sample SD across seeds as seed variation, not as a
  patient-level confidence interval. Do not imply statistical significance
  without a paired statistical analysis.
- The report's three-part story is: (1) context-aware PEFT combining the two
  3D CNN adapters, weighted-sum DenseBus and DA-VPT visual prompting; (2)
  native 3DINO plus the 2D-to-3D ViT-L/16 transfer; (3) the completed
  nine-learner ensemble study.
- The user wants Chapters 1 and 2 to read less mechanically, with a more
  engaging academic narrative while keeping a research-report register. Use
  light, precise turns of phrase; avoid slang and avoid making the text sound
  like a paper abstract stitched together from citations.
- Citation typography is controlled by the HCMUT template (`natbib` renders
  superscript citations); citation placement in a sentence is controlled by
  the location of each `\cite{...}` command. Put each citation immediately
  after the specific work or claim it supports, especially when discussing
  several papers in one paragraph. Do not collect unrelated citations at the
  end of a long sentence.
- In experimental descriptions, result prose, tables, and ensemble members,
  name the evaluated CNN baselines **DenseNet-121** and **ResNet-18**. Use
  unnumbered DenseNet/ResNet only for the architecture families or their
  original papers. The user-edited Vietnamese Introduction and protected
  abstract must not be changed during terminology cleanup.
- Keep `latex_dacn` and `latex_paper` as separate LaTeX projects because they
  use different languages and templates. Synchronize their research narrative,
  terminology, citations, and supported results without merging their source
  trees.
- Present DenseBus weighted sum as the primary design and report configuration.
  Mention DenseBus concat only in experimental result comparison tables and
  the analysis directly interpreting those comparisons. Omit it from the
  background description of the proposed method, methodology narrative,
  objectives, conclusion, and non-result parameter tables. When comparison is
  necessary, lead with weighted sum and report the measured differences
  accurately; do not imply that it scored higher when it did not.
- The user requested at least 36 relevant cited papers and Crossref checks.
  The expanded Chapters 1--2 now cite 45 distinct works. Eighteen records were
  added after selecting relevant studies from the supplied EViKO/GAViKO
  predecessor bibliographies and the 3DINO, DA-VPT, and related method papers.
  Do not cite the discontinued EViKO/GAViKO papers themselves.
- Keep figures and tables that are not yet sourced as visible placeholders.
  Use the predecessor papers only to identify relevant primary references and
  explain prior citation context; never cite the two predecessor papers
  themselves.

## Finalized title

The user finalized this Vietnamese title on 2026-11-13. Use it verbatim on the
cover and in report references to the work:

> **EViKO: Thích nghi hiệu quả Vision Transformer cho phân loại độ thoái hóa
> khớp gối từ MRI bằng adapter CNN và prompt thị giác nhận biết phân phối**

No English title has been finalized. Any English rendering should be treated as
a translation for discussion, not substituted for the approved Vietnamese
title. The user chose “thích nghi hiệu quả” and “phân loại độ thoái hóa”; do not
reopen the previous discussion about “parameter-efficient,” “grading,” or
whether “Adaptive Vision Transformer” sounds like a new backbone unless asked.

Reusing **EViKO** as the current project/framework name is intentional. Keep
the current subtitle and contribution story distinct from discontinued
predecessor directions involving context-aware visual prompt tuning and
attentional context fusion. The predecessor papers remain excluded from
citations per the user's instruction.

Terminology check: `docs/paper/DA-VPT.pdf` is titled *DA-VPT: Semantic-Guided
Visual Prompt Tuning for Vision Transformers*. Its abstract explicitly names
the proposed method “Distribution Aware Visual Prompt Tuning (DA-VPT).” Thus
“Distribution-Aware Visual Prompt Tuning” is a valid expansion in the new title;
hyphenate the compound modifier before “Visual Prompt Tuning.”

## Current three contributions

The following Vietnamese full versions are the user's approved wording and
appear in the thesis introduction.

1. **VI:** **Khung PEFT thị giác theo ngữ cảnh, kết hợp adapter CNN xuyên tầng
   với prompt thị giác hiểu phân phối (DA-VPT).** Trên backbone 3DINO đóng
   băng, mô hình dùng adapter tích chập 3D trước attention để điều chỉnh đặc
   trưng theo kênh, adapter tích chập 3D sau attention để điều chỉnh đặc trưng
   không gian, và DenseBus tổng có trọng số học được để truyền bối cảnh adapter
   giữa các tầng. DA-VPT đưa prompt thị giác vào các khối Transformer và bổ
   sung metric guidance.
2. **VI:** **Chuyển ViT-L/16 tiền huấn luyện 2D sang phân loại thể tích 3D.**
   Bộ lọc RGB của patch embedding được tổng hợp thành một kênh rồi mở rộng
   theo chiều sâu bằng trọng số Gaussian chuẩn hóa; positional embedding 2D
   được nội suy sang lưới patch thể tích. Cách này giúp ViT-L/16 ImageNet-21k
   đánh giá được trên dữ liệu MRI 3D và đối chiếu với 3DINO tiền huấn luyện
   trực tiếp trên ảnh y khoa 3D.
3. **VI:** **Đánh giá tính bổ trợ giữa các mô hình qua tìm kiếm ensemble đa
   nhóm.** Đồ án kết hợp dự đoán từ chín mô hình thuộc Full Fine-Tuning, PEFT
   và phương pháp đề xuất bằng voting và meta-learner. Trong các cấu hình được
   hiển thị sau khi sàng lọc bằng validation, hybrid có phương pháp đề xuất
   đạt Accuracy test cao nhất (`68.29%`).

### Research-paper English drafts

1. **EN:** **We propose a context-aware PEFT framework that combines
   cross-layer CNN adapters with Distribution-Aware Visual Prompt Tuning
   (DA-VPT).**
   Built on a frozen 3DINO backbone, the framework uses a pre-attention 3D
   convolutional adapter to adapt channel-wise features and a post-attention
   3D convolutional adapter to refine spatial features. A learned weighted-sum
   DenseBus propagates adapter context across layers, while DA-VPT inserts
   visual prompts into Transformer blocks and adds metric guidance during
   training.
2. **EN:** **We adapt ImageNet-21k-pretrained ViT-L/16 from 2D images to
   volumetric 3D classification.** We aggregate the RGB patch-embedding filters
   into a single-channel filter, inflate it along the depth axis using
   normalized Gaussian weights, and interpolate 2D positional embeddings onto
   the volumetric patch grid. This enables ViT-L/16 to process 3D MRI and
   supports comparison with 3DINO, which is pretrained directly on 3D medical
   images.
3. **EN:** **We investigate whether models with different error patterns can
   complement one another through ensembling.** We combine nine learners
   spanning Full Fine-Tuning, PEFT, and our proposed method using voting and
   meta-learners. Among the configurations displayed after validation-based
   shortlisting, a hybrid containing our method achieves the highest test
   accuracy (`68.29%`).

### Concise bilingual contribution versions

1. **VI:** Chúng tôi đề xuất khung PEFT theo ngữ cảnh gồm hai adapter CNN 3D
   trước và sau attention, DenseBus tổng có trọng số học được, và DA-VPT
   metric-guided trên backbone 3DINO đóng băng.  
   **EN:** We propose a context-aware PEFT framework combining pre- and
   post-attention 3D CNN adapters, learned weighted-sum DenseBus, and
   metric-guided DA-VPT on a frozen 3DINO backbone.
2. **VI:** Chúng tôi chuyển ViT-L/16 ImageNet-21k từ 2D sang MRI 3D bằng cách
   gộp bộ lọc patch RGB rồi mở rộng theo chiều sâu bằng trọng số Gaussian,
   đồng thời nội suy positional embeddings.  
   **EN:** We transfer ImageNet-21k ViT-L/16 from 2D to 3D MRI by aggregating
   RGB patch filters, inflating them along depth with Gaussian weights, and
   interpolating positional embeddings.
3. **VI:** Chúng tôi dùng voting và meta-learner để khảo sát liệu chín mô hình
   thuộc Full Fine-Tuning, PEFT và phương pháp đề xuất, với các lỗi dự đoán
   khác nhau, có thể bổ trợ nhau hay không. Hybrid chứa phương pháp đề xuất
   đạt test Accuracy cao nhất trong các cấu hình hiển thị sau sàng lọc
   validation (`68.29%`).  
   **EN:** We use voting and meta-learners to examine whether nine Full
   Fine-Tuning, PEFT, and proposed-method learners with different prediction
   errors can complement one another. Among the configurations shown after
   validation shortlisting, the hybrid containing our method achieves the
   highest test accuracy (`68.29%`).

## Ensemble experiment: authoritative current scope

### Nine final component learners

- **Full fine-tuning (4):** DenseNet121 pretrained with MoCo; ResNet18
  pretrained with MoCo; 3DINO full fine-tuning; ViT-L/16 ImageNet-21k full
  fine-tuning.
- **PEFT (4):** 3DINO + AdaptFormer; 3DINO + ConvPass; 3DINO + vanilla DVPT;
  3DINO + DA-VPT.
- **Best Ours (1):** 3DINO + DenseBus weighted sum + DA-VPT.

Each component is evaluated on matched seeds 42--46. The DA-VPT PEFT baseline
and the group's Best Ours candidate are distinct learners.

### Search and selection

- Eight methods: hard voting, soft mean, soft median, weighted soft, logistic
  regression, MLP, decision tree, and random forest.
- Search only combinations of at least two learners: `2^9 - 1 - 9 = 502`
  subsets. Multiplying by eight methods gives 4,016 configurations.
- Campaign stages: Full-FT-only, PEFT-only, and hybrid.
- Validation: patient-grouped stratified 4-fold cross-validation, repeated five
  times, for each matched model seed 42--46.
- A single global top 10% by validation Accuracy would be dominated by hybrid
  candidates. Instead select up to 80 configurations in each of five groups:
  Full-FT-only; PEFT-only without Best Ours; PEFT-only with Best Ours; hybrid
  without Best Ours; and a hybrid pool that allows Best Ours.
- The groups overlap. The current local manifest records 305 unique
  configurations after deduplicating the five Top-80 lists, evaluated on test
  for all five seeds.
- The user described showing the three highest test-Accuracy rows per group.
  The current generated local report shows five per group. The manuscript now
  uses the user's requested Top-3 display, taken from the first three rows of
  the generated ranking. Resolve this difference before final submission.
- The “with Ours” pools may include individual rows without Best Ours; always
  inspect the actual member list in a result row. The current hybrid-with-Ours
  Top-3 contains a row without Ours.
- Test-based ordering is only a descriptive view of each validation-selected
  Top-80. It is post-hoc and must not be used to select a final method or make
  a confirmatory claim.

### Findings supplied by the user and checked against local result artifacts

- Configurations that allow Best Ours are generally slightly stronger at the
  top of their groups. Best Ours appears in high-Accuracy test combinations in
  the PEFT and hybrid pools that allow it.
- Best Ours alone has reported test Accuracy of 67.14%.
- Within the Top-3 PEFT-pool rows with Ours, one weighted-soft combination
  contains AdaptFormer, ConvPass, DVPT, and Best Ours. Mean weights across five
  seeds are: Best Ours `0.447 +/- 0.196`, AdaptFormer `0.314 +/- 0.156`,
  ConvPass `0.181 +/- 0.211`, DVPT `0.057 +/- 0.076`. Ours has the largest
  mean weight in that combination, but this is not causal attribution.
- The current generated group report's Top-3 test metrics are:
  - Full-FT-only: DenseNet + ResNet, soft mean/median, `67.62 +/- 0.46%`
    Accuracy.
  - PEFT-only without Ours: AdaptFormer + ConvPass, hard vote,
    `67.13 +/- 0.84%`.
  - PEFT pool with Ours: AdaptFormer + ConvPass + Ours, hard vote,
    `67.84 +/- 0.62%`.
  - Hybrid without Ours: DenseNet + ResNet + AdaptFormer, soft median,
    `68.00 +/- 0.23%`.
  - Hybrid pool with Ours: DenseNet + ResNet + AdaptFormer + Ours, soft mean,
    `68.29 +/- 0.49%`.
- In this table, PEFT with Ours exceeds the Full-FT-only top row by 0.22
  percentage points, a descriptive difference without a significance test.
- A weighted-soft candidate can assign zero weight to a listed member; rows
  that differ only by zero-weight learners are not independent evidence.
- Hard voting produces one-hot scores; its AUC is not directly comparable to
  the probability-resolution AUC from soft methods.

### Local artifact provenance and discrepancy to keep in mind

The completed local search lives under
`output/local_ensemble_full_12_candidate_reduced_cpu_20261111/`. Its broad
source manifest enumerates 12 candidates, including four Ours configurations.
The final 9-learner comparison excludes three Ours candidates—DenseBus concat,
DenseBus concat + DA-VPT, and DenseBus weighted sum without DA-VPT—leaving only
the DenseBus weighted-sum + DA-VPT Best Ours candidate. The group-selection
manifest therefore reports the final 9-candidate eligible pool and 4,016
configurations. Do not describe the thesis experiment as a 12-learner final
comparison.

The group report is generated under
`group_top80_single_report_20261113/`; the weighted-soft report is under
`weighted_soft_top80_per_group_20261113/`. These machine-generated files
currently show five test-ranked rows per group, while the user's summary says
the thesis table should show three. The thesis uses three for now and records
this discrepancy here.

## Corrections made to the thesis in this session

- Set `main.tex` to the user's finalized Vietnamese title verbatim.
- Expanded Chapters 1 and 2 with a more connected literature narrative: knee
  OA labels versus MRI evidence; prior knee-MRI deep learning; ViT and 2D-to-3D
  transfer; native 3D medical pretraining; PEFT/adapters/prompts; cross-layer
  aggregation; MoCo-style CNN pretraining; ensemble and evaluation metrics.
- Lightly edited Chapters 3--6 to carry the same more conversational academic
  voice into the method, implementation, results, discussion, and conclusion.
  Protocols, equations, metrics, tables, and stated limitations were preserved.
- Extended `latex_dacn/.gitignore` so IDE-generated LaTeX auxiliary files stay
  out of commits alongside the ignored `build/` directory.
- Added 18 Crossref-checked references. Chapters 1--2 now cite 45 distinct
  papers, and all bibliography entries are cited there. The cited predecessor
  papers remain excluded.
- Replaced all three Vietnamese contributions in the introduction with the
  user's approved wording. Added full research-paper English drafts and concise
  Vietnamese/English versions in this handoff file.
- Updated the abstract and introduction to describe the nine-learner search.
- Replaced the old two-model ensemble results section with the nine-learner
  protocol and Top-3 group table. The table includes Accuracy, QWK, macro AUC,
  and macro F1. Test-based ranks are explicitly labeled exploratory.
- Updated the conclusion to remove the claim that the completed ensemble used
  only two models.
- The source includes placeholders for architecture/preprocessing diagrams,
  MRI examples, training curves, confusion matrix, and ensemble figures.
- Rebuilt `main.pdf` successfully on 2026-11-14 (51 pages; build intermediates
  remain under `build/`). Chapters 1--2 now cite 45 distinct works, all found in
  the bibliography; BibTeX and LaTeX report no unresolved citations. The
  bibliography metadata for DualPrompt was checked against its Crossref DOI.
- Visual inspection covered the cover, Chapters 1--6, and the reference-list
  pages. The finalized title wraps cleanly; text, headings, citations, and page
  breaks render legibly; the contribution list starts on a fresh page so its
  heading is not stranded at the foot of the preceding page. No citation is
  unresolved. Remaining log messages are template/toolchain warnings (`fancyhdr` with `memoir`, deprecated `addtodef`,
  and missing Vietnamese hyphenation patterns), one overfull line in the
  workload front matter, and underfull table cells; none affects the reviewed
  chapters or reference list.

## Open items for later review

1. Reconcile the Top-3 user description with the local generated Top-5 report.
2. Review Appendix A: it still contains the earlier two-model weighted-soft
   and post-hoc per-class analysis. Decide whether to retain it as clearly
   labeled historical supplementary analysis or remove it from the current
   story.
3. Fill in team workload percentages and task descriptions.
4. Confirm ethics wording and the public source-code URL/commit, if these are
   required in the submitted report.
5. Replace figure placeholders with approved MRI examples and final diagrams;
   add audited class-wise metrics, confusion matrices, ROC/AUC plots, and
   training curves from the exact reported checkpoints.
6. Rebuild the PDF after each material edit. Keep all intermediate files in
   `latex_dacn/build/` and verify no unresolved citations or visible layout
   defects.

## 2026-11-16 synchronization note

- The user revised `chapters/main/01-introduction.tex`; treat that file as
  user-owned and do not edit its Introduction content. The paper Introduction
  was translated from its current rationale and contributions, and the matching
  WHO 2023 citation was added to the paper bibliography.
- The two LaTeX projects keep their separate templates and source trees. Keep
  their research narrative, terminology, citations, and supported results in
  sync.
- In experiment descriptions, result prose, tables, and ensemble members, use
  DenseNet-121 and ResNet-18 for the evaluated CNN baselines. Generic
  DenseNet/ResNet remains appropriate for architecture-family discussion.
- The protected abstract, title, and declaration remain untouched. On
  2026-11-18, the user explicitly authorized one addition to the
  acknowledgements: thanking VNG for GPU funding for the experiments.

## 2026-11-18 MoCo CNN protocol synchronization

- Chapter 3 now explains why DenseNet-121 and ResNet-18 receive MoCo v2-style
  self-supervised pretraining: they serve as MRI-pretrained CNN comparators for
  both full fine-tuning ViTs and frozen-backbone PEFT methods. Describe this as
  contextual benchmarking, not an architecture-only causal comparison.
- The method description states that both the key encoder and its projector
  follow EMA updates; transfer uses the query encoder and drops both projectors
  and the queue.
- Chapter 4 records the 20 GB MoCo recipe: train split only (5,698 volumes),
  two independently augmented views, no labels/validation/test during SSL,
  physical batch 10 with `drop_last` (569 steps/epoch), four workers, BF16,
  seed 42, 100 epochs, projector dimensions 1024/128, queue 4096, temperature
  0.2, momentum 0.999, AdamW `1e-4`/weight decay `1e-4`, fixed learning rate.
- Downstream transfer initializes from the E100 query encoder, removes the
  projection heads and queue, adds a five-class classifier, then full-fine-tunes
  under the shared 20 GB supervised protocol. DenseNet-121 seeds 42--46 share
  the seed-42 E100 MoCo encoder, so their spread measures downstream variation
  conditional on that pretraining checkpoint, not independent pretraining
  variation.
- Renamed the ViT-L methodology figure label to avoid colliding with the main
  3DINO pipeline figure label.

## 2026-11-18 conclusion limitations update

- Chapter 6 limitations now note that most models confuse KL0 and KL1, including
  KL0 cases predicted as KL1, which limits recognition of very early disease
  and may affect timely consideration of non-surgical care.
- The prior seed-count/PEFT-scope limitation paragraph was replaced with the
  caveat that the proposed 2D-to-3D conversion enables ViT-L/16 to accept 3D
  MRI for comparison with native 3DINO but does not establish preservation of
  the original 2D representation; further validation is needed.
- Chapter 6 future work now has two directions: reduce false-positive KL0
  predictions under severe class imbalance while tracking recall for KL1--KL4;
  and apply xAI to inspect joint backbone-adapter representations alongside
  prompt-driven changes in Transformer attention.

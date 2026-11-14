# Reference audit for the report

The bibliography was selected for direct relevance to the current work:

- KL grading and MRI context: Kellgren & Lawrence; Roemer et al.; Peterfy et al.; Guida et al.
- Transformer and 2D-to-3D transfer: ViT; I3D as a kernel-inflation precedent; 3DINO.
- PEFT and prompt learning: VPT; LoRA; AdaptFormer; ConvPass; DA-VPT; DVPT; EVP; SSF; CBAM.
- Cross-layer information flow and CNN baselines: DenseNet; DenseFormer; ResNet; MoCo.
- Metric learning and prediction combination: Proxy Anchor; Cohen's agreement coefficient; Hanley & McNeil; Dietterich; Wolpert.
- Additional knee-MRI, volumetric-pretraining, prompting, and medical-Transformer context was selected from reference lists in the supplied predecessor and method papers. The predecessor papers themselves remain excluded.

## Crossref checks

The DOI-bearing records below were checked through the Crossref works API for title, authors, year, venue, pagination and DOI. Crossref did not provide an abstract field for many records; the local PDFs supplied with the project were used to confirm the research role and terminology for 3DINO, DA-VPT, DVPT, ConvPass and DenseFormer.

| Reference key | Crossref record checked |
|---|---|
| kellgren1957radiological | 10.1136/ard.16.4.494 |
| roemer2022imaging | 10.1016/j.joca.2021.04.018 |
| peterfy2008oaiMRI | 10.1016/j.joca.2008.06.016 |
| guida2021knee3dcnn | 10.3390/app11115196 |
| xu2025generalizable3d | 10.1038/s41746-025-02035-w |
| jia2022vpt | 10.1007/978-3-031-19827-4_41 |
| chen2022adaptformer | 10.52202/068431-1212 |
| jie2024convpass | 10.3233/FAIA240489 |
| lian2022ssf | 10.52202/068431-0009 |
| ren2025davpt | 10.1109/CVPR52734.2025.00411 |
| he2025dvpt | 10.1016/j.neunet.2025.107168 |
| liu2023evp | 10.1109/CVPR52729.2023.01862 |
| kim2020proxyanchor | 10.1109/CVPR42600.2020.00330 |
| huang2017densenet | 10.1109/CVPR.2017.243 |
| pagliardini2024denseformer | 10.52202/079017-4336 |
| dietterich2000ensemble | 10.1007/3-540-45014-9_1 |
| wolpert1992stacked | 10.1016/S0893-6080(05)80023-1 |
| cohen1960agreement | 10.1177/001316446002000104 |
| hanley1982meaning | 10.1148/radiology.143.1.7063747 |
| lin2020focal | 10.1109/TPAMI.2018.2858826 |
| he2020moco | 10.1109/CVPR42600.2020.00975 |
| he2016resnet | 10.1109/CVPR.2016.90 |
| woo2018cbam | 10.1007/978-3-030-01234-2_1 |
| altman1986criteria | 10.1002/art.1780290816 |
| hunter2011moaks | 10.1016/j.joca.2011.05.004 |
| schiratti2021progression | 10.1186/s13075-021-02634-4 |
| berrimi2024multiview | 10.1016/j.compmedimag.2024.102371 |
| panfilov2025multimodal | 10.1109/JBHI.2025.3536170 |
| caron2021dino | 10.1109/ICCV48922.2021.00951 |
| he2022mae | 10.1109/CVPR52688.2022.01553 |
| tang2022swin3dssl | 10.1109/CVPR52688.2022.02007 |
| deng2009imagenet | 10.1109/CVPR.2009.5206848 |
| kornblith2019transfer | 10.1109/CVPR.2019.00277 |
| guida2023multimodal | 10.1007/s00521-023-08214-8 |
| alexopoulos2023early | 10.1016/j.ostima.2023.100112 |
| tolpadi2020tkr | 10.1038/s41598-020-63395-9 |
| chen2023mim3d | 10.1109/WACV56688.2023.00201 |
| wang2022l2p | 10.1109/CVPR52688.2022.00024 |
| wang2022dualprompt | 10.1007/978-3-031-19809-0_36 |
| hatamizadeh2022unetr | 10.1109/WACV51458.2022.00181 |
| pedoia2018cnn | 10.1002/jmri.26246 |

The report currently contains 45 distinct bibliography records, and all 45 are cited in Chapters 1--2. The 18 additions above were selected for relevance to knee MRI/OA, volumetric medical imaging, 2D-to-3D/3D Transformer context, self-supervised pretraining, or prompt learning. For `pedoia2018cnn`, Crossref records online publication in 2018 and print publication in 2019; the BibTeX year follows the 2019 volume 49, issue 2 citation.

Crossref confirms the DenseNet CVPR 2017 page range as 2261--2269; the earlier draft had an incorrect range and has been corrected. The SSF record confirms pages 109--123. ConvPass is indexed with both the ECAI 2024 event and the *Frontiers in Artificial Intelligence and Applications* series (IOS Press); the BibTeX entry retains both fields. DenseFormer metadata uses the NeurIPS 2024 record, not an unrelated paper with the same name. The 2D-to-3D I3D paper uses DOI 10.1109/CVPR.2017.502 and pages 4724--4733.

LoRA and MoCo v2 are cited by their arXiv identifiers because Crossref title/DOI queries did not return an exact DOI-bearing record for these works. Their author lists, titles, and identifiers were checked against the arXiv records; no DOI is invented. The Vision Transformer paper is cited by its ICLR proceedings record and arXiv identifier because no Crossref DOI is available. Crossref did not provide abstracts for several proceedings records; supplied PDFs were used to confirm method descriptions where available.

## Explicit exclusions

docs/paper/EViKO.pdf and docs/paper/GAViKO_2_columns.pdf were read only as predecessor/reference-selection material. Neither paper is cited or listed in references.bib, because those research directions were discontinued and must not be presented as the current work.

## Citation scope notes

- 3DINO is cited as the source of the pretrained backbone; the report does not claim that the group created 3DINO.
- DA-VPT and DVPT are described as related methods. The report distinguishes the project's configured implementations from exact reproductions of the papers.
- Proxy Anchor is cited for the metric objective family; the report calls the project loss a variant and does not claim exact reproduction.
- EVP is cited as the high-frequency visual prompting method; the project's FFT-input baseline is explicitly identified as a variant.
- DenseNet MoCo pretraining is called MoCo v2-style because the project implementation changes the original paper's data, queue, batch, and optimization recipe.
- The Gaussian patch-kernel inflation and the positional interpolation are described as this project's implementation. The report does not attribute that exact combination to the I3D paper.
- DenseBus is presented as a project design inspired by cross-layer feature reuse, not as a reproduction or renaming of DenseFormer.
- The ensemble study is reported as an empirical application of established voting/stacking methods, not as a new ensemble algorithm.

## Metadata still requiring a final human check

- The project team's workload percentages, source-code URL/commit, ethics statement, and report-submission date are not inferable from the cited papers and remain open for confirmation.

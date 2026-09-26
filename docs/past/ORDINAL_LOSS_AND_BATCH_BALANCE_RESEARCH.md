# Ordinal loss, batch composition, and augmentation — research note

_Prepared 2026-07-27. This is a research/design note only: it does not change the active training protocol or queue._

## Executive conclusion

There is good evidence that **ordinal-aware objectives can help KL grading**, but the strongest direct evidence is for **radiographs/X-ray**, not MRI. The methods are also not one single "ordinal loss": published work includes scalar regression, cost-sensitive softmax, cumulative-link threshold models, CORAL, CORN, and focal-plus-ordinal hybrids. Therefore, a result from one formulation does not validate our present formulation automatically.

For the current project, the most immediate data-composition problem is the batch-wise metric/ProxyAnchor-style loss used by DA-VPT, not ordinary focal/cross-entropy classification. With batch size 8, KL4 is absent from about 78.8% of batches and only about 7.7% of batches contain all five grades. A class-balanced cross-batch embedding memory is a cleaner future remedy for this loss than making global image augmentation stronger.

## Current project facts

### Training distribution

The current training split has 5,698 exams:

| KL grade | Count | Share | Probability it is absent from an iid batch of 8 |
|---:|---:|---:|---:|
| 0 | 2,265 | 39.75% | 1.7% |
| 1 | 1,036 | 18.18% | 20.1% |
| 2 | 1,494 | 26.22% | 8.8% |
| 3 | 736 | 12.92% | 33.1% |
| 4 | 167 | 2.93% | 78.8% |

Only approximately 7.7% of iid batches of size 8 contain every KL grade. This is an expected consequence of the class distribution, not a loader bug.

### Existing augmentation

`code/eviko_conv/data.py` and the baseline data path already apply substantial stochastic training augmentation:

- affine scale 0.9–1.1, rotation up to 15°, translation up to 5%, and a random flip (grouped spatial transform, probability 0.8);
- one intensity transform with probability 0.8: Gaussian noise, bias field, Gaussian blur, motion, or gamma adjustment.

Thus stronger generic augmentation would not make rare grades more frequent as labels. It can improve scanner/intensity robustness, but can also erase or distort severity-bearing MRI signals (cartilage, meniscus, BML and subtle osteophyte-related context). Any new MRI augmentation must be visually audited for label preservation.

## What the literature actually uses

### 1. Scalar regression: Antony et al. (2016)

Antony et al. model KL grade as a continuous scalar and train a one-output head with mean squared error:

\[
L_{MSE}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2.
\]

They compare this with 5-class cross-entropy on knee X-rays. This encodes distance naturally, but it has no calibrated categorical probability model and rounded predictions are used for discrete grades.

### 2. Cost-sensitive softmax: Chen et al. (2019)

Chen et al. define an ordinal penalty matrix \(W\). For a true grade \(m\), predicting a farther grade \(i\) receives a larger penalty \(w_{i,m}\). With softmax probabilities \(p_i\), their construction can be written as an expected cost:

\[
L_{cost}(m,p)=\sum_i \bar w_{i,m}p_i,
\]

where the diagonal cost is zero and off-diagonal costs grow with ordinal distance. Their implementation presents an equivalent form using \(q_m=1-p_m\) for the true class and \(q_i=p_i\) otherwise; they report using the **square** of their proposed scalar loss for the final model.

This is the closest published family to our present softmax-distance penalty, but it is not identical.

### 3. Cumulative-link / threshold ordinal regression: Yong et al. (2022)

For \(K\) ordered grades, predict one latent severity score \(s(x)\) and \(K-1\) ordered cut points. A standard cumulative-link parameterization is

\[
P(Y\le r\mid x)=\sigma(\theta_r-s(x)),\qquad r=0,\ldots,K-2.
\]

Training is binary cross-entropy over the threshold targets \(\mathbb 1[Y\le r]\) (equivalently one may use \(\mathbb 1[Y>r]\) with the signs reversed). Yong et al.'s Ordinal Regression Module describes this cumulative-link approach with four cut points for five KL grades.

### 4. CORAL

CORAL uses \(K-1\) threshold labels \(z_r=\mathbb 1[y>r]\) and binary losses,

\[
L_{CORAL}=\sum_{r=0}^{K-2} BCEWithLogits(a_r,z_r),
\]

but shares the same feature weight across thresholds: \(a_r=w^Th+b_r\). This construction enforces rank-consistent threshold probabilities. It is a true ordinal output head, unlike a plain 5-way softmax.

### 5. CORN

CORN also has \(K-1\) binary tasks, but models them conditionally:

\[
P(Y>r\mid x)=\prod_{j=0}^{r}P(Y>j\mid Y>j-1,x).
\]

For threshold \(r\), its BCE is evaluated only for examples eligible for that condition (\(y>r-1\)). This is exactly the broad design in `code/eviko_conv/losses.py`. It can be useful for ordinal consistency, but high thresholds have few positive cases in our data, so B=8 makes their gradients especially sparse/noisy.

### 6. Focal ordinal losses

Focal-ordinal studies combine a hard-example focal term with an ordinal-distance term. This is conceptually close to our `FocalOrdinalLoss`, but the exact formula and weights are paper-specific. The KOA review notes positive results but also that performance was not uniformly stable and that focal \(\gamma\) and the loss weights require tuning.

## Current implementation versus these formulations

### `OrdinalCELoss`

The present code implements

\[
L_{ours}=CE(\text{logits},y)+\frac{1}{B}\sum_{b=1}^{B}\sum_{k=0}^{4}p_{b,k}(k-y_b)^2.
\]

The distance term has implicit coefficient **1.0**. It is a 5-way softmax classifier with an expected squared-distance regularizer.

- It is related to cost-sensitive softmax, especially because quadratic distance resembles the weighting in QWK.
- It is **not** cumulative-link, CORAL, or CORN.
- It does not enforce ordered threshold probabilities.
- Its coefficient has not yet been justified by a local loss-weight sweep; therefore failure at \(\lambda=1\) is not evidence against ordinal structure in general.

### `FocalOrdinalLoss`

The baseline implementation uses

\[
L_{ours}=L_{focal}(\gamma=1.2)+\lambda\frac{1}{B}\sum_{b,k}p_{b,k}(k-y_b)^2.
\]

This is closer in spirit to focal-ordinal papers. Previous local variants with \(\lambda=0.1\) and \(0.25\) are useful only after the v3 reproducibility control is confirmed; they must not be over-interpreted while the control itself is unstable.

### Implemented formulation controls (queued 2026-07-27)

Two output-head controls are now implemented on the unchanged DenseTransformer-v3 ViT-B:

- **CORAL:** `a_r=s(h)-b_r`, with one shared learned severity score and strictly ordered
  thresholds `b_r`. Targets are `1[y>r]`. Class probabilities are recovered from adjacent
  survival-probability differences.
- **CORN:** predicts `q_r=P(Y>r | Y>r-1,x)` and optimizes threshold `r` only on eligible
  examples. Marginal survival probabilities are `S_r=prod_{j<=r} q_j`, then converted to
  five class probabilities by adjacent differences.

The standard class prediction for both is the number of marginal threshold probabilities
above 0.5; AUC uses the full reconstructed five-class probability vector. These two runs are
gated behind the exact native-3DINO backbone-swap pair and otherwise keep protocol B8/BF16/NW8/
seed42/30 epochs unchanged. Their purpose is a formulation-level test; they do not replace a
later seed replication or loss-weight/calibration study.

## Interpretation for MRI KOA

`Review_KOA.pdf` is useful context, but it makes an important distinction: KL is a **radiographic** ordinal grading system. MRI studies in the review often focus on segmentation, MRI-specific structural scores (for example MOAKS/WORMS), phenotype modelling, or scanner/domain generalization. The review identifies MRI work using MixUp and adversarial adaptation for cross-scanner robustness, but that is not direct evidence that such augmentation fixes KL-grade imbalance or improves ordinal loss on our MRI classification task.

So the scientifically accurate claim is: ordinal objectives are well-motivated and have repeated promising results for **X-ray KL grading**; their benefit for our MRI pipeline remains an empirical question that needs a controlled v3/3DINO experiment.

## Should we alter batches or augmentation?

### Yes, but prioritize the interventions differently

1. **DA-VPT / metric loss: prioritize a class-balanced cross-batch memory (XBM/queue).**
   Keep normal image batches at B=8, but compute the metric/proxy term against a detached memory containing recent embeddings from every KL grade (for example a bounded per-class queue). This gives rare classes positives and negatives without requiring every physical MRI batch to contain all labels. The queue must be updated deterministically and must contain training samples only.

2. **Classification losses: test a class-aware sampler as a separate ablation, not as an unannounced default.**
   A B=8 batch could include at least one sample from each grade plus three sampled residual slots. This increases KL4 exposure from roughly 167 to about 4.3 augmented views per epoch, but changes the effective training prior. Evaluate natural-prevalence accuracy, macro recall/F1, QWK, per-class recall and calibration—not accuracy alone.

3. **Augmentation: reuse existing stochastic augmentation with rare-class oversampling first.**
   Oversampling makes the existing affine/intensity randomness generate additional rare-class views. Do not initially add cross-grade MixUp/CutMix: interpolated anatomy and labels are difficult to interpret for an ordinal MRI grade. Scanner-style intensity perturbations can be studied later for domain robustness, after visual QA; they are not the first remedy for batch class absence.

### Minimal later experiment design

Do not simultaneously change sampler, augmentation, and loss. Once the current reproducibility control is resolved, the smallest informative set is:

| Question | Control | One changed factor | Primary readout |
|---|---|---|---|
| Does balanced sampling help ordinary classification? | v3 focal, natural batches | same model, class-aware batches | macro recall/F1, QWK, calibration, accuracy |
| Is DA-VPT hurt by missing in-batch classes? | best adapter + DA-VPT, natural B=8 | same run + balanced cross-batch memory | ML loss stability, prompt quality, test metrics |
| Does ordinal representation help? | same backbone/adapter and sampled batches | softmax focal vs one threshold head (CORAL or CORN) | QWK/MAE plus accuracy and calibration |

This isolates each causal question. A physical batch-size sweep can follow later; it should not be confused with the memory-bank test.

## References

- Antony et al., *Quantifying radiographic knee osteoarthritis severity using deep convolutional neural networks*, 2016: https://arxiv.org/abs/1609.02469
- Chen et al., *Knee Osteoarthritis Assessment Using an Ordinal Regression Module*, 2019: https://pmc.ncbi.nlm.nih.gov/articles/PMC9531250/
- Yong et al., *Knee osteoarthritis grading using an ordinal regression module*, 2022: http://eprints.um.edu.my/40701/
- Cao, Mirjalili and Raschka, *Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation* (CORAL), 2019: https://arxiv.org/abs/1901.07884
- Shi, Cao and Raschka, *Deep Neural Networks for Rank-Consistent Ordinal Regression Based on Conditional Probabilities* (CORN), 2021: https://arxiv.org/abs/2111.08851
- Liu et al., *A Novel Focal Ordinal Loss for Knee Osteoarthritis Severity Classification*, 2022: https://doi.org/10.1007/s11063-022-10857-y
- Local review: `docs/Review_KOA.pdf`.

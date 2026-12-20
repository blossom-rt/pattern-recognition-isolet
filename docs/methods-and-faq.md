# Experimental Methodology, Protocols, and Technical FAQ

[English](methods-and-faq.md) | [简体中文](methods-and-faq_zh.md)

This document details the experimental design, evaluation protocols, statistical rigor safeguards, and technical Q&A for the ISOLET bottleneck diagnosis study, staying numerically consistent with [`paper/paper.pdf`](../paper/paper.pdf) and all scripts in `experiments/`.

---

## 0. Research Question and Main Conclusion

ISOLET (Isolated Letter Speech Recognition) consists of 150 speakers each uttering the 26 English letters twice, pre-extracted into 617 acoustic features. Rather than chasing leaderboard tweaks, this project addresses a diagnostic question:

> **Why do switching representations, upgrading classifiers, tuning hyperparameters, or building ensembles all stall near ~96% accuracy on ISOLET's official speaker-disjoint split?**

We decompose this ceiling into three independently testable hypotheses:
1. **Representation bottleneck**: feature redundancy or insufficient dimensionality discards discriminative information;
2. **Classifier-capacity bottleneck**: individual models lack capacity or are under-tuned;
3. **Class-separability bottleneck**: specific letter pairs inherently overlap in the acoustic feature space.

Controlled experiments rule out the first two hypotheses and confirm the third: across three distinct classifier families, **78.0%–81.8%** of test errors occur within same-vowel letter groups (e.g., M–N, B–E, P–T). Collapsing the 26 classes into 8 vowel groups and retraining the exact same pipelines drives accuracy to **98.33%–99.42%**.

---

## 1. Dataset and Splitting Protocol

### 1.1 Data Composition

- **Source**: Cole & Fanty (1991), UCI ML Repository #54 ([DOI: 10.24432/C51G69](https://doi.org/10.24432/C51G69)).
- **Sample count**: The full design is $`150 \times 26 \times 2 = 7800`$ utterances; the released dataset contains **7,797 samples**, missing 3 recordings (letter F has 298 samples, M has 299, and the remaining 24 classes have 300 each).
- **Feature vector**: Each sample is a pre-extracted **617-dimensional real vector** (spectral coefficients and contour features). Because UCI does not provide a per-dimension physical mapping, we treat it as a fixed acoustic representation and interpret error structure using **English letter-name vowel groups** as an external phonetic prior.

### 1.2 Official Speaker-Disjoint Split vs. Random Split

- **Official split**: `isolet1+2+3+4.data` (6,238 samples, 120 speakers) for training and `isolet5.data` (1,559 samples, 30 disjoint speakers) for testing—matching realistic speaker-independent deployment.
- **Speaker leakage in random splits** (`experiments/experiment_speaker.py`): Ignoring speaker boundaries with an 80/20 random split (5-seed average) inflates Linear SVM accuracy from 96.02% to 96.77% (**+0.75 pp**). Holding the training set fixed and switching test evaluation from "second utterance of the same speakers" to "30 unseen speakers" drops Linear SVM by **0.71 pp**, while exemplar-based 1-NN drops by **3.56 pp**. This directly quantifies why all main experiments enforce the official speaker-disjoint split.

---

## 2. Feature Representations and Dimensionality Reduction

### 2.1 K-L Transform and Principal Component Analysis (PCA)

PCA centers the data, performs orthogonal eigendecomposition on $`\Sigma = \frac{1}{n}X_c^{\mathsf T}X_c`$, and retains the top $`d`$ directions explaining 95% of cumulative variance.

- **Sample-size effect on 95% dimension**: Fitting PCA on 3,898 (50/50 split), 6,238 (official train), and 7,797 (all samples) requires **166, 170, and 173 dimensions**, respectively. Fewer samples amplify the Marchenko–Pastur upward bias $`(1+\sqrt{p/n})^2`$ on leading eigenvalues, artificially steepening the cumulative curve and reducing the apparent 95% dimension.
- **Unsupervised limitation**: PCA ignores labels; dominant speech variance directions often capture speaker timbre, loudness, and channel variation rather than letter identity. The top two PCs explain only 33.8% of variance, and 1-NN on 170D PCA makes 180 errors (88.45%), virtually unchanged from raw 617D features (178 errors, 88.58%).

### 2.2 Fisher's Criterion and Linear Discriminant Analysis (LDA)

LDA maximizes the generalized Rayleigh quotient $`J(w) = \frac{w^{\mathsf T}S_b w}{w^{\mathsf T}S_w w}`$ via the generalized eigenproblem $`S_b w = \lambda S_w w`$:

1. **Structural dimensionality cap $`c - 1 = 25`$**: $`S_b = \sum_{i=1}^{c} P_i(\mu_i - \mu)(\mu_i - \mu)^{\mathsf T}`$ sums $`c`$ rank-1 matrices subject to $`\sum_{i=1}^{c} P_i(\mu_i - \mu) = 0`$, so $`\mathrm{rank}(S_b) \le c - 1 = 25`$ regardless of input dimensionality.
2. **Whitening property ($`S_w`$-orthonormality)**: Projection vectors from `scipy.linalg.eigh(S_b, S_w)` satisfy $`w^{\mathsf T}S_w w = 1`$, making within-class covariance the identity matrix. **Never re-normalize projection columns to unit Euclidean norm**, as doing so breaks whitening and distorts distances. Retaining whitening makes textbook LDA and K-L Mean Discriminant Compression produce identical error counts across all 5 classifiers on the 1,559 official test samples (91 / 99 / 83 / 94 / 81).
3. **Shrinkage regularization**: The training-set condition number is $`\kappa(S_w) = 1.015 \times 10^5`$, causing whitening to amplify tail noise. Applying Ledoit–Wolf shrinkage $`\hat{S}_w = (1-\alpha)S_w + \alpha\frac{\mathrm{tr}(S_w)}{p}I`$ cuts 25D LDA Minimum Distance errors from 91 (94.16%) to 85 (94.55%), 1-NN from 99 (93.65%) to 85 (94.55%), and brings RBF-SVM to 70 errors (95.51%, within **0.51 pp** of raw 617D at 96.02%).

### 2.3 Comparison of K-L Discriminant Variants

| Variant | Construction | Test Errors (Min-Dist / 1-NN) | Behavior & Mechanism |
|---|---|---:|---|
| K-L Mean Discriminant Selection | Select top 25 $`S_w`$ eigenvectors by $`J_j = u_j^{\mathsf T}S_b u_j / \lambda_j`$ (unwhitened) | 297 / 290 | Unwhitened variances span orders of magnitude; high-amplitude axes dominate Euclidean distance |
| K-L Mean Discriminant Compression | Whiten $`S_w`$, then apply K-L to whitened $`S_b'`$ (top 25D) | 91 / 99 | Spans the exact same subspace as textbook LDA; identical error counts across all 5 classifiers |
| K-L Variance Discriminant Selection | Select top 25D by ascending entropy of within-class variance shares $`\tilde{r}_{ij} = P_i \sigma_{ij}^2 / \lambda_j`$ | 2,565 / 2,691 (50/50 split) | Dividing by tiny $`\lambda_j`$ amplifies tail noise; variance criterion mismatches Euclidean centroid templates |

### 2.4 Classical MDS and t-SNE

- **Classical MDS**: Applies eigendecomposition to the doubly centered squared distance matrix $`B = -\frac{1}{2} J D^{\odot 2} J`$. On centered data, classical MDS is mathematically identical to PCA (2D aligned relative residual $`1.53 \times 10^{-15}`$) and differs from `sklearn.manifold.MDS`'s iterative metric MDS (SMACOF).
- **t-SNE**: Minimizes KL divergence between high-dimensional Gaussian neighborhoods and a low-dimensional heavy-tailed $`t`$-distribution, preserving local neighborhoods rather than global distances. Consequently, on 2D t-SNE, global-centroid Minimum Distance suffers **33.55%** error (523 errors, 66.45% accuracy), while local 1-NN achieves **15.14%** error (236 errors, 84.86% accuracy)—a direct illustration of matching representation geometry to classifier inductive bias.

---

## 3. Classifiers, Kernel-Width Coupling, and Ensembling

### 3.1 RBF Kernel-Width Coupling with Dimensionality (`experiment_gamma.py`)

In README Table 1, 170D PCA + RBF-SVM gets 53 errors, seemingly beating raw 617D (62 errors). This occurs because `scikit-learn`'s default `gamma='scale'` ($`\gamma = \frac{1}{p \cdot \mathrm{Var}(X)}`$) couples tightly with feature dimension $`p`$. Re-parameterizing kernel width via the training-set median squared distance $`\gamma = c / \mathrm{median}(\lVert x_i - x_j \rVert^2)`$ makes raw 617D and PCA perform nearly identically at matched $`c`$ (53 vs. 52 errors at $`C=1, c=2`$; raw 617D reaches 50 errors at $`C=10, c=2`$). The apparent PCA advantage under default settings is therefore a kernel-scale artifact.

### 3.2 Leakage-Free Hyperparameter Selection (`experiment_tuning.py`)

To prevent optimistic bias from tuning on the test set, the grid $`C \in \{1, 3, 10\}`$, $`c \in \{0.5, 1, 2, 5\}`$ is evaluated strictly via 5-fold stratified CV on the 6,238 training samples. CV selects `C=10, c=2` (97.39% training CV), which scores **96.79%** (50 errors, 95% CI `[95.92%, 97.67%]`) on a single `isolet5` evaluation. Even oracle test-set grid selection improves by only 2 samples (+0.13 pp), confirming that the 96%–97% plateau is not due to under-tuning.

### 3.3 Ensembling and Error Correlation (`experiment_fusion.py`)

A 9-member heterogeneous hard-voting ensemble (6 classifiers on 617D + 3 shrinkage-LDA frontend pipelines) achieves **96.34%** (57 errors), trailing the single CV-tuned RBF-SVM (96.79%, 50 errors) by 0.45 pp (McNemar $`b=6, c=13, p=0.17`$, not significant).

The root cause is strong error correlation across models:
- Strong models (Linear SVM, RBF-SVM, MLP) share pairwise error Jaccard similarities of **0.51–0.58**;
- 5-NN has lower standalone accuracy (91.28%) but the lowest error Jaccard similarity with Linear SVM (**0.253**), offering the highest complementary diversity;
- All 9 members fail simultaneously on **22 test samples**, capping any voting rule at a theoretical ceiling of **98.59%**.

---

## 4. Error Structure Analysis and Vowel-Collapse Intervention

### 4.1 A Priori Vowel Grouping (`experiment_error.py`)

Before inspecting classification errors, the 26 letters are partitioned into 8 groups strictly by the primary vowel of their English letter names:

| Primary Vowel | Letters | Count |
|---|---|---:|
| `/eɪ/` | A, H, J, K | 4 |
| `/iː/` | B, C, D, E, G, P, T, V, Z | 9 |
| `/ɛ/` | F, L, M, N, S, X | 6 |
| `/aɪ/` | I, Y | 2 |
| `/oʊ/` | O | 1 |
| `/juː/` | Q, U | 2 |
| `/ɑːr/` | R | 1 |
| `/w/` | W | 1 |

- **Cross-classifier consistency**: Within-vowel-group errors account for **78.0%** (Minimum Distance), **81.8%** (1-NN), and **81.5%** (RBF-SVM) of all test errors.
- **Geometry vs. confusion**: Across all $`\binom{26}{2} = 325`$ unordered letter pairs (59 within-group, 266 cross-group), LDA centroid distance correlates negatively with symmetric confusion count (Spearman $`\rho = -0.408`$, $`p = 1.83 \times 10^{-14}`$). Within-group centroid distance averages 0.75× that of cross-group pairs (12.22 vs. 16.20), while mean pairwise confusion is **16.0× higher** (1.20 vs. 0.075). The most confused pairs are M–N (15), B–E (10), and P–T (6).
- **Why Spearman rank correlation**: Confusion counts across 325 pairs are heavily right-skewed (mostly 0, with a few pairs at 10–15); Spearman is robust to extreme values and does not assume linearity. Centroid distance serves as a **geometric proxy** for phonetic similarity rather than a direct causal claim.

### 4.2 Vowel-Collapse Intervention (`experiment_collapse.py`)

Holding features, training split, and classifiers fixed, we collapse the 26 letter labels into the 8 vowel groups and retrain each pipeline from scratch (LDA accordingly fits $`8 - 1 = 7`$ dimensions):

| Pipeline | 26-Class Acc | 26-Class Mapped to 8 Groups (No Retrain) | Retrained on 8 Groups |
|---|---:|---:|---:|
| Shrinkage LDA + Min-Dist | 94.55% (85 err) | 98.59% (22 err) | **98.65%** (21 err) |
| Shrinkage LDA + 1-NN | 94.55% (85 err) | 98.72% (20 err) | **98.72%** (20 err) |
| Raw 617D + 1-NN | 88.58% (178 err) | 97.63% (37 err) | **98.33%** (26 err, +152 samples) |
| Raw 617D + RBF-SVM | 96.02% (62 err) | 99.10% (14 err) | **99.42%** (9 err) |

All pipelines saturate near 98.3%–99.4% once within-vowel distinctions are removed, confirming that residual 26-class errors stem primarily from within-group letter discrimination.

---

## 5. Statistical Significance and Scope Boundaries (`experiment_significance.py`)

On $`N = 1559`$ test samples, **1 sample = 0.064 pp**, and a single model's 95% CI near 96% spans roughly **±0.97 pp**. Model comparisons on the shared test set therefore use the continuity-corrected paired McNemar's test:

| Paired Comparison | Only First Wrong ($`b`$) | Only Second Wrong ($`c`$) | $`\chi^2`$ | $`p`$ | Verdict ($`\alpha=0.05`$) |
|---|---:|---:|---:|---:|---|
| Tuned RBF-SVM vs. 9-Member Ensemble | 6 | 13 | 1.89 | 0.1687 | Not significant |
| Linear SVM vs. 9-Member Ensemble | 19 | 14 | 0.48 | 0.4862 | Not significant |
| Linear SVM vs. Tuned RBF-SVM | 18 | 6 | 5.04 | 0.0247 | Significant (uncorrected) |
| Linear SVM vs. PCA + RBF-SVM | 19 | 10 | 2.21 | 0.1374 | Not significant |
| Linear SVM vs. Shrinkage LDA + RBF-SVM | 25 | 33 | 0.84 | 0.3580 | Not significant |
| 1-NN vs. Textbook LDA + 1-NN | 130 | 51 | 33.61 | $`6.72 \times 10^{-9}`$ | **Highly significant** |
| Min-Dist vs. Textbook LDA + Min-Dist | 136 | 31 | 64.77 | $`8.88 \times 10^{-16}`$ | **Highly significant** |
| Textbook LDA + 1-NN vs. Shrinkage LDA + 1-NN | 40 | 26 | 2.56 | 0.1096 | Not significant |

Because 8 independent tests at $`\alpha=0.05`$ inflate the family-wise error rate to $`1 - 0.95^8 = 34\%`$, only $`p < 10^{-4}`$ is treated as strong statistical evidence; smaller differences are reported cautiously as directional or non-significant.

---

## 6. Technical FAQ

**Q1: Why prefer linear feature extraction (PCA/LDA) over feature selection?**  
ISOLET's 617 features are dense, strongly correlated spectral descriptors whose discriminative signal is spread across many coordinates. Linear extraction aggregates cross-feature correlations, and LDA shows that just 25 linear combinations preserve nearly all class-discriminative information.

**Q2: Why does LDA dramatically improve 1-NN while slightly hurting Linear SVM?**  
1-NN and Minimum Distance rely on unweighted Euclidean distance and cannot suppress noisy axes in 617D; LDA's supervised projection and whitening remove noise ($`p < 10^{-8}`$). SVM already learns max-margin weights directly in 617D, so projecting down to 25D discards a small amount of boundary detail (Linear SVM errors rise from 62 to 94 for textbook LDA and 103 for shrinkage LDA).

**Q3: Why does Minimum Distance match 1-NN in 25D LDA space?**  
Minimum Distance is Bayes-optimal under spherical equal-covariance Gaussians with equal priors. Raw 617D violates this assumption badly (87.43%), whereas whitened 25D LDA normalizes within-class covariance to the identity matrix, lifting Minimum Distance to 94.16% (and matching 1-NN at 94.55% under shrinkage LDA).

**Q4: Could the 8-group vowel partition suffer from post-hoc data snooping?**  
No. The grouping is defined a priori from English phonology (letter-name primary vowels) before inspecting any errors and is never used during training. Three distinct classifier families independently produce 78.0%, 81.8%, and 81.5% within-group error shares, ruling out coincidence.

**Q5: What are the practical takeaways for speech systems and future work?**  
1. **Edge deployment**: Under compute/memory constraints, a 25D shrinkage-LDA frontend paired with a lightweight classifier nearly matches full 617D performance (within 0.51 pp) while compressing feature storage by ~25×.  
2. **Breaking the accuracy ceiling**: Stacking generic classifiers yields negligible gains. More promising directions include hierarchical classification (vowel group first, then targeted consonant discrimination), cost-sensitive losses for confusable pairs like M–N and B–E, or end-to-end deep models on raw waveforms/spectrograms to capture transient consonant cues.

---

## 7. Reference Table of Core Numbers (Unified Protocol)

| Metric | Value | Source Script |
|---|---|---|
| Total samples / classes / dims | 7,797 (7,800 − 3) / 26 / 617 | `common.py` |
| Official split (speaker-disjoint) | 6,238 train (120 speakers) / 1,559 test (30 speakers) | `experiment_speaker.py` |
| PCA 95% variance dimension | 166 (3,898) / 170 (official 6,238) / 173 (all 7,797) | `experiment_matrix.py` |
| LDA rank cap & conditioning | $`c - 1 = 25`$; $`\kappa(S_w) = 1.015 \times 10^5`$ | `experiment_error.py` |
| Raw 617D (Min-Dist / 1-NN / Linear SVM / RBF-SVM) | 196 / 178 / 62 / 62 errors (best 96.02%) | `experiment_matrix.py` |
| Textbook LDA 25D (Min-Dist / 1-NN / Linear SVM / RBF-SVM) | 91 / 99 / 94 / 81 errors (best 94.80%) | `experiment_matrix.py` |
| Shrinkage LDA 25D (Min-Dist / 1-NN / RBF-SVM) | 85 (94.55%) / 85 (94.55%) / 70 (95.51%) errors | `experiment_significance.py` |
| 5-fold CV-tuned RBF-SVM (`C=10, c=2`) | 96.79% (50 errors, 95% CI `[95.92%, 97.67%]`) | `experiment_tuning.py` |
| 9-member ensemble / voting ceiling | 96.34% (57 errors) / 98.59% (22 shared errors) | `experiment_fusion.py` |
| Within-vowel-group error share (Min-Dist / 1-NN / RBF-SVM) | 78.0% / 81.8% / 81.5% | `experiment_error.py` |
| Centroid distance vs. confusion (325 pairs) | Spearman $`\rho = -0.408`$, $`p = 1.83 \times 10^{-14}`$; within-group 16.0× cross-group | `experiment_error.py` |
| 26 → 8 vowel-group retrain (LDA Min-Dist / 1-NN / RBF-SVM) | 98.65% / 98.33% / 99.42% | `experiment_collapse.py` |
| Random-split inflation / unseen-speaker drop (Linear SVM) | +0.75 pp / −0.71 pp | `experiment_speaker.py` |
| Single-sample resolution / 95% CI near 96% | 1 sample = 0.064 pp / ±0.97 pp | `experiment_significance.py` |

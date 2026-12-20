# Mathematical Foundations: An Intuitive Guide (From Scratch)

[English](math-from-scratch.md) | [简体中文](math-from-scratch_zh.md)

This guide is written for readers with a lighter background in linear algebra and probability/statistics, and pairs with the formal derivations in [`math-foundations.md`](math-foundations.md). It follows three principles throughout:

1. **Conclusion first, derivation second, ISOLET numbers last**;
2. **Every high-dimensional concept is illustrated with a 2D–3D hand-calculable example** (617D shares the exact same geometry as 2D, differing only in coordinate count);
3. **Every concept includes a "Back to ISOLET" note** tied directly to the empirical results in `experiments/`.

---

## 1. Notation and Matrix Basics

### 1.1 Samples, Point Clouds, and the Data Matrix

Each spoken utterance in ISOLET is pre-extracted as 617 real numbers—a vector $`x = (x_1, x_2, \dots, x_{617})`$, which can be viewed as a point in 617-dimensional space; the 26 English letters form 26 point clouds. Stacking all 7,797 samples as rows yields the data matrix $`X \in \mathbb{R}^{7797 \times 617}`$ (the official training split is $`6238 \times 617`$).

| Symbol | Meaning |
|---|---|
| $`x^{\mathsf T}`$ | Vector transpose (column vector to row vector) |
| $`\sum_{i=1}^{n}`$ | Summation operator |
| $`\lVert x \rVert`$ | Euclidean norm (vector length), $`\lVert x \rVert^2 = \sum_k x_k^2`$ |
| $`x^{\mathsf T}y`$ | Inner product $`\sum_k x_k y_k`$, measuring directional alignment |
| $`\mathrm{Var}(\cdot),\enspace E[\cdot]`$ | Variance and expectation (mean) |

### 1.2 Intuition for the Quadratic Form $`x^{\mathsf T}Ax`$

For a symmetric square matrix $`A`$, $`x^{\mathsf T}Ax`$ outputs a scalar that acts like a "matrix-weighted score" for vector $`x`$. For example, given

```math
A = \begin{pmatrix}1 & 0 \\ 0 & 100\end{pmatrix}, \qquad x = (3, 2)^{\mathsf T},
```

we have

$$x^{\mathsf T}Ax = 3^2 \times 1 + 2^2 \times 100 = 9 + 400 = 409.$$

Dimensions with larger diagonal entries carry greater weight—this is the geometric intuition behind the feature-scaling issue below.

---

## 2. Euclidean Distance and the Feature-Scale Trap

The squared Euclidean distance between two points $`x, y`$ is $`\lVert x - y \rVert^2 = \sum_k (x_k - y_k)^2`$, which sums every dimension with **equal weight**. When feature scales differ by orders of magnitude, unweighted distance breaks down.

### Hand-Calculated Counterexample

Consider two classes:
- Class A centered at $`(0, 0)`$, Class B centered at $`(1, 1)`$;
- Both classes fluctuate by $`\pm 10`$ along $`x`$ (high noise, almost no discriminative power) and by $`\pm 0.1`$ along $`y`$ (sharp discriminative direction).

For a test point $`(5, 0)`$ (whose $`y`$-coordinate matches Class A exactly):
- **Raw Euclidean distance**: to A is $`\sqrt{5^2 + 0^2} = 5.00`$, to B is $`\sqrt{4^2 + (-1)^2} = 4.12`$ → **misclassified as B**.
- **After rescaling by standard deviation ($`x/10,\enspace y/0.1`$):** to A is $`\sqrt{0.5^2 + 0^2} = 0.50`$, to B is $`\sqrt{0.4^2 + (-10)^2} = 10.01`$ → **correctly classified as A**.

### Back to ISOLET

In `experiments/experiment_matrix.py`, the 25 directions selected by "K-L Mean Discriminant Selection" are **unwhitened**, so their variances span several orders of magnitude; Minimum Distance and 1-NN suffer **297 / 290** test errors. In contrast, "K-L Mean Discriminant Compression" (which whitens first, equivalent to LDA) achieves **91 / 99** errors on the exact same classifiers. The difference comes entirely from equalizing within-class scales.

---

## 3. Variance, Covariance, and Data Ellipsoids

1D variance measures spread: for $`\{1, 2, 3, 7, 8, 9\}`$ (mean 5), the variance is $`\sigma^2 = (16+9+4+4+9+16)/6 = 9.667`$.

Describing the shape of a 2D point cloud requires three numbers: the $`x`$-variance $`\sigma_x^2`$, the $`y`$-variance $`\sigma_y^2`$, and the covariance $`\sigma_{xy} = \frac{1}{n}\sum_i (x_i - \bar{x})(y_i - \bar{y})`$, assembled into the symmetric covariance matrix:

```math
\Sigma = \begin{pmatrix}\sigma_x^2 & \sigma_{xy} \\ \sigma_{xy} & \sigma_y^2\end{pmatrix}.
```

### Hand-Calculated Example

For four points $`(1,1), (2,3), (3,2), (4,4)`$ with mean $`(2.5, 2.5)`$, centering gives $`(-1.5,-1.5), (-0.5,0.5), (0.5,-0.5), (1.5,1.5)`$:
- $`\sigma_x^2 = \sigma_y^2 = (2.25+0.25+0.25+2.25)/4 = 1.25`$;
- $`\sigma_{xy} = (2.25-0.25-0.25+2.25)/4 = 1.0`$.

Thus the sample covariance matrix is

```math
\Sigma = \begin{pmatrix}1.25 & 1.0 \\ 1.0 & 1.25\end{pmatrix}.
```

$`\sigma_{xy} > 0`$ indicates the cloud is stretched along the bottom-left to top-right diagonal—geometrically a tilted ellipse.

### Back to ISOLET

A 617D covariance matrix has $`617 \times 618 / 2 \approx 1.9 \times 10^5`$ free parameters, whereas the official training set has only 6,238 samples. With far more parameters than samples, direct covariance estimation is severely ill-conditioned.

---

## 4. Eigenvalues, Eigenvectors, and Lagrange Multipliers

A matrix $`A`$ rotates most vectors, but for an eigenvector $`u`$ it only scales its length:

$$Au = \lambda u.$$

For the Section 3 covariance matrix

```math
\Sigma = \begin{pmatrix}1.25 & 1 \\ 1 & 1.25\end{pmatrix},
```

the eigenvectors are $`u_1 = \frac{1}{\sqrt{2}}(1, 1)`$ ($`\lambda_1 = 2.25`$) and $`u_2 = \frac{1}{\sqrt{2}}(1, -1)`$ ($`\lambda_2 = 0.25`$). They align exactly with the major and minor axes of the ellipse and are orthogonal (the spectral theorem for real symmetric matrices guarantees real eigenvalues and mutually orthogonal eigenvectors, and positive semi-definiteness of covariance matrices ensures they are non-negative).

### Why Must the Maximum-Variance Direction Be an Eigenvector?

To maximize projected variance $`f(w) = w^{\mathsf T}\Sigma w`$ subject to unit norm $`g(w) = w^{\mathsf T}w = 1`$, the objective gradient and constraint gradient must be parallel at any extremum ($`\nabla f = \lambda \nabla g`$). Forming the Lagrangian:

$$L(w, \lambda) = w^{\mathsf T}\Sigma w - \lambda(w^{\mathsf T}w - 1), \qquad \frac{\partial L}{\partial w} = 2\Sigma w - 2\lambda w = 0 \implies \Sigma w = \lambda w.$$

Left-multiplying by $`w^{\mathsf T}`$ gives $`w^{\mathsf T}\Sigma w = \lambda`$, so the eigenvalue itself equals the projected variance along that direction.

---

## 5. PCA: Procedure, Sample-Size Effect, and Limitations

PCA pipeline: center the data → estimate the covariance matrix $`\Sigma`$ (or apply SVD directly to the centered matrix) → take the top $`d`$ eigenvectors by descending eigenvalue to form $`W`$ → project $`y = W^{\mathsf T}(x - \mu)`$.

- **Cumulative variance ratio**: $`r(d) = \frac{\sum_{i=1}^d \lambda_i}{\sum_{i=1}^p \lambda_i}`$. In the Section 3 example, $`r(1) = 2.25 / 2.5 = 90\%`$.
- **Why more samples require *more* dimensions to reach 95% variance**: On ISOLET, fitting PCA on 3,898 / 6,238 / 7,797 samples requires **166 / 170 / 173** dimensions for 95% variance. With fewer samples, the top sample eigenvalues are inflated by the Marchenko–Pastur upward bias factor $`(1 + \sqrt{p/n})^2`$ (1.95 → 1.73 → 1.64), making the cumulative curve artificially steep; as $`n`$ grows, spectral estimation becomes more accurate and the true long tail emerges, requiring more dimensions to reach 95%.
- **Unsupervised limitation**: PCA ignores class labels. In speech data, the largest-variance directions often reflect speaker timbre and channel effects rather than letter identity. The top two principal components capture only 33.8% of total variance, and 1-NN on 170D PCA still scores 88.45% (180 errors), far behind 25D LDA (93.65%, 99 errors).

---

## 6. Whitening: Turning an Ellipsoid into a Unit Sphere

Given $`S_w = U\Lambda U^{\mathsf T}`$, define the whitening matrix $`W = U\Lambda^{-1/2}`$: $`U`$ rotates the coordinate frame to align with the principal axes, and $`\Lambda^{-1/2}`$ rescales every axis by its standard deviation to unit length, yielding

$$W^{\mathsf T} S_w W = I.$$

Using the Section 3 matrix, we obtain

```math
W = \begin{pmatrix}0.707 & 0.707 \\ 0.707 & -0.707\end{pmatrix}\begin{pmatrix}1/\sqrt{2.25} & 0 \\ 0 & 1/\sqrt{0.25}\end{pmatrix} = \begin{pmatrix}0.471 & 1.414 \\ 0.471 & -1.414\end{pmatrix},
```

which satisfies $`W^{\mathsf T}\Sigma W = I`$.

After whitening, Euclidean distance equals Mahalanobis distance: $`\lVert W^{\mathsf T}(x - \mu) \rVert^2 = (x - \mu)^{\mathsf T}S_w^{-1}(x - \mu)`$. This matches the spherical equal-covariance assumption of the Minimum Distance classifier, boosting its ISOLET accuracy from **87.43%** (196 errors) on raw 617D features to **94.16%** (91 errors) in the 25D whitened LDA space.

> **Implementation note**: Generalized eigenvectors returned by `scipy.linalg.eigh(S_b, S_w)` already satisfy $`w^{\mathsf T}S_w w = 1`$ (whitened). Do **not** re-normalize columns to unit Euclidean norm, as doing so destroys whitening and increases test errors.

---

## 7. Total Variance Decomposition and the $`c - 1`$ Dimensionality Cap of LDA

### 1D Hand-Calculated Verification

Let Class A = $`\{1, 2, 3\}`$ (mean 2) and Class B = $`\{7, 8, 9\}`$ (mean 8), with overall mean 5:
- Total scatter $`S_t = 9.667`$;
- Within-class scatter $`S_w = \frac{(1+0+1)+(1+0+1)}{6} = 0.667`$;
- Between-class scatter $`S_b = \frac{3(2-5)^2 + 3(8-5)^2}{6} = 9`$;
- Check: $`S_w + S_b = 0.667 + 9 = 9.667 = S_t`$.

### Why Does 26-Class LDA Have At Most 25 Dimensions?

Between-class scatter $`S_b = \sum_{i=1}^c P_i(\mu_i - \mu)(\mu_i - \mu)^{\mathsf T}`$ is a weighted sum of $`c`$ rank-1 matrices subject to the linear constraint $`\sum_{i=1}^c P_i(\mu_i - \mu) = 0`$. Just as 3 class centroids $`(0,0), (1,0), (0,1)`$ span at most a 2D plane ($`3 - 1 = 2`$), we always have $`\mathrm{rank}(S_b) \le c - 1`$. Thus 26 classes admit at most **25** non-zero discriminant directions, regardless of whether the raw feature dimension is 617 or higher.

---

## 8. Fisher's Criterion and Shrinkage Covariance Estimation

Fisher's criterion maximizes the ratio of between-class to within-class scatter $`J(w) = \frac{w^{\mathsf T}S_b w}{w^{\mathsf T}S_w w}`$. Because $`J(w)`$ is invariant to scalar scaling of $`w`$, we fix $`w^{\mathsf T}S_w w = 1`$ and apply Lagrange multipliers to obtain the generalized eigenvalue problem $`S_b w = \lambda S_w w`$.

On ISOLET, $`S_w`$ has condition number $`\kappa(S_w) = 1.015 \times 10^5`$, so estimation noise along tiny-eigenvalue directions is amplified during whitening. Trace-preserving shrinkage $`\hat{S}_w = (1-\alpha)S_w + \alpha\frac{\mathrm{tr}(S_w)}{p}I`$ lifts the smallest eigenvalues:

- **Hand-calculated intuition**: If eigenvalues are $`(100, 1, 0.0001)`$ (condition number $`10^6`$, mean 33.7), setting $`\alpha = 0.1`$ shifts them to roughly $`(93.4, 4.27, 3.37)`$, dropping the condition number to 28.
- **Back to ISOLET**: Shrinkage LDA cuts 25D 1-NN errors from 99 to 85 (94.55%), and brings 25D RBF-SVM to 70 errors (95.51%—trailing 617D raw features by only 0.51 percentage points (pp)).

---

## 9. Classifier Intuition and the Kernel-Width Trap

1. **Minimum Distance**: Assigns a sample to the nearest class centroid; equivalent to Bayes optimal decision under spherical equal-covariance Gaussians, hence highly sensitive to feature scaling (raw 87.43% → whitened LDA 94.16%).
2. **$`k`$-Nearest Neighbors**: Distribution-free, but Euclidean distance concentration degrades performance in high dimensions. On raw ISOLET features, 1-NN scores 88.58% (178 errors) and 5-NN scores 91.28% (136 errors). In the 9-member voting ensemble, **5-NN** has the lowest individual accuracy yet the lowest error Jaccard similarity with Linear SVM (**0.253**), providing the highest complementary diversity.
3. **SVM and RBF Kernel-Width Coupling**: SVM maximizes the classification margin, with the boundary determined solely by support vectors. In the RBF kernel $`K(x, z) = \exp(-\gamma \lVert x - z \rVert^2)`$, `scikit-learn`'s default `gamma='scale'` equals $`\frac{1}{p \cdot \mathrm{Var}(X)}`$ and drifts with feature dimension $`p`$. Normalizing kernel width by the training-set median squared distance $`\gamma = c / \mathrm{median}(\lVert x_i - x_j \rVert^2)`$ makes raw 617D and 170D PCA match closely at the same $`c`$ (53 vs. 52 errors at $`C=1, c=2`$), proving that the 53 errors of PCA + RBF-SVM in README Table 1 are a default-hyperparameter scaling artifact rather than a dimensionality-reduction gain.

---

## 10. Classical MDS and t-SNE

- **Classical MDS**: Given only a pairwise distance matrix $`D`$, double centering $`B = -\frac{1}{2} J D^{\odot 2} J`$ recovers the inner-product Gram matrix $`X_c X_c^{\mathsf T}`$. For three points $`A(0,0), B(3,0), C(0,4)`$ (distances 3, 4, 5), hand calculation gives $`B_{11} = -\frac{1}{2}(0 - \frac{25}{3} - \frac{25}{3} + \frac{100}{9}) = 2.778`$, which equals the squared norm $`1 + \frac{16}{9} = 2.778`$ of centered $`A'(-1, -4/3)`$. Thus **classical MDS is mathematically identical to PCA** (2D ISOLET residual $`1.53 \times 10^{-15}`$).
- **t-SNE**: Matches high-dimensional Gaussian neighborhood probabilities to a low-dimensional heavy-tailed $`t`$-distribution by minimizing KL divergence. Because it preserves local neighborhoods rather than global distances, Minimum Distance (which relies on global centroids) suffers a **33.55%** error rate (66.45% accuracy, 523 errors) on 2D t-SNE, whereas local 1-NN achieves **15.14%** error (84.86% accuracy, 236 errors).

---

## 11. Statistical Significance: Is a Difference Above Noise?

1. **Resolution and Confidence Intervals**: With test size $`N = 1559`$, **1 sample = 0.064 pp**, and a 95% confidence interval near 96% spans roughly **±0.97 pp**. CV-tuned RBF-SVM (96.79%, 50 errors, 95% CI `[95.92%, 97.67%]`) and the 9-member ensemble (96.34%, 57 errors) differ by only 7 samples (0.45 pp), with heavily overlapping CIs.
2. **Paired McNemar's Test**: Examines only discordant samples ($`b`$ wrong by A only, $`c`$ wrong by B only), with continuity-corrected statistic $`\chi^2 = \frac{(\lvert b-c \rvert - 1)^2}{b+c}`$:
   - 1-NN vs. Textbook LDA + 1-NN: $`b = 130, c = 51 \Rightarrow \chi^2 = 33.61, p = 6.72 \times 10^{-9}`$ (highly significant);
   - CV-tuned RBF-SVM vs. 9-member ensemble: $`b = 6, c = 13 \Rightarrow \chi^2 = 1.89, p = 0.1687`$ (not significant).
3. **Spearman Rank Correlation**: Pairwise confusion counts are heavily right-skewed; rank correlation is robust to outliers and yields $`\rho = -0.408, p = 1.83 \times 10^{-14}`$ across all 325 ISOLET letter pairs.
4. **Multiple Comparisons**: Running 8 independent tests at $`\alpha = 0.05`$ yields a $`1 - 0.95^8 = 34\%`$ chance of at least one false positive, so only $`p < 10^{-4}`$ is treated as strong statistical evidence.

---

## 12. Quick Conceptual FAQ

- **Why can't covariance eigenvalues be negative?** Because $`w^{\mathsf T}\Sigma w = \mathrm{Var}(w^{\mathsf T}x) \ge 0`$, so every covariance matrix is positive semi-definite.
- **Why does LDA dramatically improve 1-NN while slightly hurting Linear SVM?** 1-NN cannot filter out noisy directions in 617D space, so LDA's supervision and whitening help hugely (178 → 99 errors). SVM already learns optimal margin weights in 617D, so compressing to 25D discards some boundary information (62 → 94 errors for textbook LDA, 103 for shrinkage LDA).
- **Why do all classifiers perform poorly in 2D embeddings?** In 617D, average inter-class centroid separation is roughly 3× the within-class spread; projecting 26 classes into 2D inevitably forces severe geometric overlap.
- **Was 96.79% cherry-picked on the test set?** No. Default Linear SVM already reaches 96.02%, and the tuned RBF-SVM (96.79%, 50 errors) selected `C=10, c=2` strictly via 5-fold CV on the training set before a single test-set evaluation.

---

## 13. One-Page Formula Cheat Sheet

| Formula | Intuitive Meaning | Role in ISOLET |
|---|---|---|
| $`w^{\mathsf T}\Sigma w = \mathrm{Var}(w^{\mathsf T}x)`$ | Projected variance = covariance quadratic form | Starting point for PCA / LDA |
| $`\Sigma w = \lambda w`$ | Eigenvectors scale without rotating | PCA |
| $`W^{\mathsf T}S_w W = I`$ | Whitening: turn ellipsoid into unit sphere | LDA output coordinates |
| $`(x-\mu)^{\mathsf T}S_w^{-1}(x-\mu)`$ | Mahalanobis distance (scale-invariant) | Explains Minimum Distance gain |
| $`S_t = S_w + S_b`$ | Total scatter = within-class + between-class | Separates PCA from LDA |
| $`\mathrm{rank}(S_b) \le c - 1`$ | Discriminant rank capped by class count | 26 classes → at most 25D |
| $`\hat{S}_w = (1-\alpha)S_w + \alpha\frac{\mathrm{tr}(S_w)}{p}I`$ | Shrinkage lifts tiny eigenvalues | Fixes $`\kappa(S_w) = 1.015 \times 10^5`$ |
| $`\gamma = c / \mathrm{median}(\lVert x_i - x_j \rVert^2)`$ | Dimension-invariant RBF kernel width | Removes `gamma='scale'` artifact |
| $`B = -\frac{1}{2}JD^{\odot 2}J`$ | Double centering recovers Gram matrix | Classical MDS = PCA |
| $`\chi^2 = \frac{(\lvert b - c \rvert - 1)^2}{b + c}`$ | Paired McNemar's test | Separates real gains from sample noise |

# Mathematical Foundations (Formal Derivations)

[English](math-foundations.md) | [简体中文](math-foundations_zh.md)

This document complements [`methods-and-faq.md`](methods-and-faq.md): while the latter focuses on experimental design and methodological rigor, this document presents formal derivations, validity assumptions, and failure boundaries for every mathematical tool used in the project.

---

## 1. Overall Mathematical Pipeline

All mathematical tools in this project connect along a single progression:

$$\text{Data Matrix } X \enspace \longrightarrow \enspace \text{Covariance / Scatter Matrices} \enspace \longrightarrow \enspace \text{Eigen / Singular Value Decomposition} \enspace \longrightarrow \enspace \text{Coordinates and Whitening} \enspace \longrightarrow \enspace \text{Distance and Classification} \enspace \longrightarrow \enspace \text{Statistical Inference}$$

Specifically, it spans five modules:
1. **Linear Algebra**: covariance matrices, spectral decomposition of symmetric matrices, quadratic forms, and Singular Value Decomposition (SVD).
2. **Constrained Optimization**: Lagrange multipliers and generalized Rayleigh quotients.
3. **Probability & Decision Theory**: multivariate Gaussians and Bayes minimum-error classification.
4. **Kernel Methods**: SVM dual formulation, KKT conditions, and RBF kernel-width scaling.
5. **Statistical Inference**: binomial confidence intervals, paired McNemar's test, Spearman rank correlation, and multiple-comparison control.

---

## 2. Vectors, Distances, and Covariance Matrices

### 2.1 Implicit Assumptions of Euclidean Distance

For $`x, y \in \mathbb{R}^p`$, the squared Euclidean distance is

$$\lVert x - y \rVert^2 = \sum_{k=1}^{p} (x_k - y_k)^2.$$

Because it weights every coordinate equally, Euclidean distance implicitly assumes equal scale, equal importance, and independence across dimensions. When coordinate variances span several orders of magnitude, high-variance axes dominate distance calculations (as seen in unwhitened K-L Mean Discriminant Selection).

### 2.2 Covariance Matrix and the High-Dimensional Estimation Dilemma

For a random vector $`x \in \mathbb{R}^p`$ with mean $`\mu = E[x]`$, the covariance matrix is

$$\Sigma = E\big[(x - \mu)(x - \mu)^{\mathsf T}\big] \in \mathbb{R}^{p \times p}.$$

- Diagonal entries are feature variances; off-diagonal entries are pairwise covariances.
- $`\Sigma`$ is real, symmetric, and positive semi-definite: for any $`w \in \mathbb{R}^p`$, $`w^{\mathsf T}\Sigma w = \mathrm{Var}(w^{\mathsf T}x) \ge 0`$.

A $`p \times p`$ symmetric matrix has $`p(p+1)/2`$ free parameters. At $`p = 617`$, this equals **190,653 parameters** estimated from only $`n = 6238`$ official training samples—the root cause of the ill-conditioned within-class scatter matrix ($`\kappa(S_w) \sim 10^5`$) and the need for shrinkage regularization.

### 2.3 Projected Variance Identity

For any projection direction $`w \in \mathbb{R}^p`$:

$$\mathrm{Var}(w^{\mathsf T}x) = E\big[(w^{\mathsf T}(x - \mu))^2\big] = w^{\mathsf T} E\big[(x - \mu)(x - \mu)^{\mathsf T}\big] w = w^{\mathsf T}\Sigma w.$$

This identity converts "finding the maximum-variance direction" directly into "maximizing a quadratic form." Geometrically, $`w^{\mathsf T}\Sigma w = c`$ defines a centered hyper-ellipsoid whose principal axes are the eigenvectors of $`\Sigma`$ with semi-axis lengths proportional to $`\sqrt{\lambda_i}`$.

---

## 3. Spectral Decomposition and PCA Derivation

### 3.1 Spectral Theorem for Real Symmetric Matrices

Since $`\Sigma`$ is real symmetric positive semi-definite, there exists an orthogonal matrix $`U`$ ($`U^{\mathsf T}U = I`$) and a diagonal matrix $`\Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_p)`$ such that

$$\Sigma = U\Lambda U^{\mathsf T}, \qquad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p \ge 0.$$

Key properties:
1. $`\sum_{i=1}^p \lambda_i = \mathrm{tr}(\Sigma) = \sum_{k=1}^p \mathrm{Var}(x_k)`$ (eigenvalues sum to total variance);
2. The number of non-zero eigenvalues equals $`\mathrm{rank}(\Sigma)`$;
3. Eigenvectors are mutually orthogonal, forming an uncorrelated coordinate basis.

### 3.2 Deriving Maximum-Variance Directions via Lagrange Multipliers

To maximize $`w^{\mathsf T}\Sigma w`$ subject to $`\lVert w \rVert^2 = w^{\mathsf T}w = 1`$, form the Lagrangian:

$$L(w, \lambda) = w^{\mathsf T}\Sigma w - \lambda(w^{\mathsf T}w - 1).$$

Setting the gradient to zero yields:

$$\frac{\partial L}{\partial w} = 2\Sigma w - 2\lambda w = 0 \implies \Sigma w = \lambda w.$$

Left-multiplying by $`w^{\mathsf T}`$ gives $`w^{\mathsf T}\Sigma w = \lambda w^{\mathsf T}w = \lambda`$. Hence maximum variance is attained at the top eigenvector $`u_1`$ with value $`\lambda_1`$. Inductively imposing orthogonality constraints $`w^{\mathsf T}u_j = 0`$ ($`j < k`$) yields the top $`d`$ principal directions $`u_1, \dots, u_d`$.

The cumulative variance ratio is

$$r(d) = \frac{\sum_{i=1}^{d}\lambda_i}{\sum_{i=1}^{p}\lambda_i}.$$

On the official ISOLET training set ($`n = 6238`$), the smallest dimension satisfying $`r(d) \ge 0.95`$ is $`d = 170`$.

---

## 4. Whitening and Mahalanobis Distance

### 4.1 Whitening Transform

For a symmetric positive-definite within-class scatter matrix $`S_w = U\Lambda U^{\mathsf T}`$, define the whitening matrix

$$W = U\Lambda^{-1/2}, \qquad \Lambda^{-1/2} = \mathrm{diag}(\lambda_1^{-1/2}, \dots, \lambda_p^{-1/2}).$$

The transformed coordinates $`z = W^{\mathsf T}x`$ have identity within-class scatter:

$$W^{\mathsf T} S_w W = \Lambda^{-1/2} U^{\mathsf T} (U\Lambda U^{\mathsf T}) U\Lambda^{-1/2} = I.$$

### 4.2 Euclidean Distance in Whitened Space Equals Mahalanobis Distance

For any sample $`x`$ and class centroid $`\mu_i`$:

$$\lVert W^{\mathsf T}(x - \mu_i) \rVert^2 = (x - \mu_i)^{\mathsf T} W W^{\mathsf T} (x - \mu_i) = (x - \mu_i)^{\mathsf T} S_w^{-1} (x - \mu_i).$$

The right-hand side is the **squared Mahalanobis distance** under covariance $`S_w`$. Whitening isotropizes ellipsoidal class distributions into unit spheres, fulfilling the spherical equal-covariance assumption of the Minimum Distance classifier (raising its ISOLET accuracy from 87.43% in raw 617D space to 94.16% in whitened 25D LDA space).

### 4.3 Numerical Implementation Note: $`S_w`$-Normalization vs. Unit Euclidean Norm

Generalized eigenvectors returned by `scipy.linalg.eigh(S_b, S_w)` are already normalized to $`w^{\mathsf T} S_w w = 1`$ (preserving whitening). Dividing each column by its Euclidean norm $`\lVert w \rVert_2`$ breaks whitening and distorts Euclidean distances. Keeping $`w^{\mathsf T}S_w w = 1`$, textbook LDA and "whiten $`S_w`$ then apply K-L to $`S_b'`$ (K-L Mean Discriminant Compression)" produce identical test error counts across all 5 classifiers (91 / 99 / 83 / 94 / 81).

---

## 5. Scatter Matrices and the $`c - 1`$ Dimensionality Cap of LDA

### 5.1 Total Variance Decomposition

With class priors $`P_i`$, class means $`\mu_i`$, and global mean $`\mu = \sum_{i=1}^c P_i \mu_i`$, define total scatter $`S_t`$, between-class scatter $`S_b`$, and within-class scatter $`S_w`$:

$$S_b = \sum_{i=1}^{c} P_i (\mu_i - \mu)(\mu_i - \mu)^{\mathsf T}, \qquad S_w = \sum_{i=1}^{c} P_i E\big[(x - \mu_i)(x - \mu_i)^{\mathsf T} \mid x \in \omega_i\big].$$

Substituting $`x - \mu = (x - \mu_i) + (\mu_i - \mu)`$ into $`S_t`$ and using $`E[x - \mu_i \mid x \in \omega_i] = 0`$ eliminates the cross terms, yielding

$$S_t = S_w + S_b.$$

PCA decomposes $`S_t`$ alone (unsupervised), whereas LDA maximizes $`S_b`$ relative to $`S_w`$ (supervised).

### 5.2 Proof of $`\mathrm{rank}(S_b) \le c - 1`$

$`S_b`$ is the sum of $`c`$ rank-1 matrices $`P_i(\mu_i - \mu)(\mu_i - \mu)^{\mathsf T}`$. Because the centered class-mean vectors $`\{\mu_i - \mu\}_{i=1}^c`$ satisfy the linear dependence

$$\sum_{i=1}^{c} P_i(\mu_i - \mu) = \sum_{i=1}^{c} P_i\mu_i - \Big(\sum_{i=1}^{c} P_i\Big)\mu = 0,$$

they span a subspace of dimension at most $`c - 1`$, so $`\mathrm{rank}(S_b) \le c - 1`$. Consequently, $`S_b w = \lambda S_w w`$ has at most $`c - 1`$ non-zero generalized eigenvalues. For $`c = 26`$ letter classes, the discriminant subspace is strictly capped at **25 dimensions**, independent of raw feature dimensionality.

---

## 6. Fisher's Criterion and Shrinkage Covariance Estimation

### 6.1 Generalized Rayleigh Quotient and Generalized Eigenproblem

Fisher's criterion

$$J(w) = \frac{w^{\mathsf T} S_b w}{w^{\mathsf T} S_w w}$$

is invariant under non-zero scalar scaling ($`J(kw) = J(w)`$). Fixing $`w^{\mathsf T} S_w w = 1`$ and forming the Lagrangian gives:

$$L(w, \lambda) = w^{\mathsf T} S_b w - \lambda(w^{\mathsf T} S_w w - 1) \implies S_b w = \lambda S_w w.$$

### 6.2 Avoiding Explicit Inversion and Ledoit–Wolf Shrinkage

On the ISOLET training split, $`\kappa(S_w) = \lambda_{\max}(S_w)/\lambda_{\min}(S_w) = 1.015 \times 10^5`$. Explicitly forming $`S_w^{-1} S_b`$ amplifies estimation noise along tiny-eigenvalue directions. Best practice:
1. Solve the generalized eigenproblem directly (Cholesky factorization $`S_w = LL^{\mathsf T}`$, reducing to the symmetric standard eigenproblem on $`L^{-1} S_b L^{-\mathsf T}`$);
2. Apply trace-preserving shrinkage to ill-conditioned $`S_w`$:

$$\hat{S}_w = (1 - \alpha) S_w + \alpha \frac{\mathrm{tr}(S_w)}{p} I, \qquad \alpha \in [0, 1].$$

This preserves total within-class variance $`\mathrm{tr}(\hat{S}_w) = \mathrm{tr}(S_w)`$ while lifting tiny eigenvalues and sharply reducing the condition number.

---

## 7. Singular Value Decomposition (SVD) and High-Dimensional Sample-Size Effects

For a centered data matrix $`X_c \in \mathbb{R}^{n \times p}`$ with SVD $`X_c = U\Sigma V^{\mathsf T}`$, the sample covariance satisfies

$$\frac{1}{n} X_c^{\mathsf T} X_c = V \Big(\frac{1}{n}\Sigma^2\Big) V^{\mathsf T}.$$

The right singular vectors $`V`$ are the PCA principal directions, $`\sigma_i^2/n`$ are the covariance eigenvalues, and the principal component scores are $`X_c V = U\Sigma`$. Since $`\mathbf{1}^{\mathsf T} X_c = 0`$, $`\mathrm{rank}(X_c) \le \min(n - 1, p)`$; when $`p > n`$, SVD or eigendecomposition of the $`n \times n`$ Gram matrix $`X_c X_c^{\mathsf T}`$ reduces complexity from $`O(p^3)`$ to $`O(n^3)`$.

### Mechanism Behind PCA 95% Dimension Increasing with Sample Size

Random matrix theory (the Marchenko–Pastur law) shows that when $`p/n`$ is non-negligible, the top sample covariance eigenvalues are inflated by approximately $`(1 + \sqrt{p/n})^2`$. On ISOLET ($`p = 617`$):

| Fitted Samples $`n`$ | $`p/n`$ | Inflation Factor $`(1+\sqrt{p/n})^2`$ | Dimensions for 95% Variance |
|---:|---:|---:|---:|
| 3,898 (50/50 split) | 0.158 | 1.95 | 166 |
| 6,238 (official train) | 0.099 | 1.73 | 170 |
| 7,797 (all samples) | 0.079 | 1.64 | 173 |

Fewer samples cause stronger upward bias in leading eigenvalues, making the cumulative variance curve reach 95% prematurely; as $`n`$ grows, spectral estimation sharpens and the true tail reappears, monotonically increasing the 95% dimension.

---

## 8. Probabilistic and Geometric Foundations of Classifiers

### 8.1 From Bayes Optimal Decision to Minimum Distance

Under equal-covariance Gaussian class conditionals $`p(x \mid \omega_i) = \mathcal{N}(\mu_i, \Sigma)`$, expanding the log-posterior and dropping the class-independent quadratic term $`-\frac{1}{2}x^{\mathsf T}\Sigma^{-1}x`$ yields a linear discriminant function:

$$g_i(x) = x^{\mathsf T}\Sigma^{-1}\mu_i - \frac{1}{2}\mu_i^{\mathsf T}\Sigma^{-1}\mu_i + \ln P(\omega_i).$$

Further assuming $`\Sigma = \sigma^2 I`$ and equal priors reduces $`g_i(x)`$ monotonically to $`-\lVert x - \mu_i \rVert^2`$, i.e., the Minimum Distance classifier.

### 8.2 Asymptotic Error Bound and Bias–Variance Trade-Off of $`k`$-NN

Cover & Hart (1967) proved that as $`n \to \infty`$, the asymptotic 1-NN error rate $`R_{\text{1NN}}`$ and Bayes optimal error rate $`R^*`$ satisfy $`R^* \le R_{\text{1NN}} \le 2R^*`$. (Note that this asymptotic bound cannot be inverted on finite samples to infer $`R^*`$.) On raw ISOLET features, 5-NN (91.28%) outperforms 1-NN (88.58%), indicating substantial local single-sample noise that larger $`k`$ smooths out.

---

## 9. Support Vector Machines and RBF Kernel-Width Coupling

### 9.1 Soft-Margin Primal and Dual Formulations

$$\min_{w, b, \xi} \frac{1}{2}\lVert w \rVert^2 + C\sum_{i=1}^{n}\xi_i \quad \text{s.t.}\quad y_i(w^{\mathsf T}x_i + b) \ge 1 - \xi_i, \enspace \xi_i \ge 0.$$

Dual problem:

$$\max_{\alpha} \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j K(x_i, x_j) \quad \text{s.t.}\quad 0 \le \alpha_i \le C, \enspace \sum_{i=1}^{n}\alpha_i y_i = 0.$$

By KKT complementary slackness, only samples on or violating the margin have $`\alpha_i > 0`$ (support vectors).

### 9.2 RBF Kernel Width and Dimension-Invariant Parameterization

The RBF kernel $`K(x, z) = \exp(-\gamma \lVert x - z \rVert^2)`$ has an effective neighborhood radius $`r \approx 1/\sqrt{\gamma}`$. `scikit-learn`'s default $`\gamma = \frac{1}{p \cdot \mathrm{Var}(X)}`$ shifts with feature dimension $`p`$, confounding cross-representation comparisons. Parameterizing kernel width via the training-set median squared distance $`\gamma = c / \mathrm{median}(\lVert x_i - x_j \rVert^2)`$ (`experiments/experiment_gamma.py`) gives:

| Representation | Dim | Default `gamma='scale'` Equiv. $`c`$ | Errors ($`C=1, c=1`$) | Errors ($`C=1, c=2`$) | Errors ($`C=1, c=5`$) |
|---|---:|---:|---:|---:|---:|
| Raw Features | 617 | 0.913 | 62 | 53 | 53 |
| PCA | 170 | 1.921 | 61 | 52 | 54 |
| LDA | 25 | 0.666 | 80 | 85 | 89 |

At matched $`c`$, Raw and PCA error counts are virtually identical, confirming that PCA's apparent default-setting edge is a hyperparameter-coupling artifact.

---

## 10. Geometric View of Dimensionality Reduction: PCA, Classical MDS, and t-SNE

1. **PCA Minimum Reconstruction Error Equivalence**: For any orthonormal-column matrix $`W \in \mathbb{R}^{p \times d}`$, $`\lVert x_i \rVert^2 = \lVert WW^{\mathsf T}x_i \rVert^2 + \lVert (I - WW^{\mathsf T})x_i \rVert^2`$, so maximizing retained variance is equivalent to minimizing squared reconstruction error $`\sum_i \lVert x_i - WW^{\mathsf T}x_i \rVert^2`$.
2. **Classical MDS Equals PCA**: Let $`D^{\odot 2}`$ be the elementwise squared Euclidean distance matrix and $`J = I - \frac{1}{n}\mathbf{1}\mathbf{1}^{\mathsf T}`$. For centered data $`X_c`$, the doubly centered matrix $`B = -\frac{1}{2} J D^{\odot 2} J = X_c X_c^{\mathsf T}`$ is the Gram matrix; its eigendecomposition $`Z = U\Lambda^{1/2}`$ matches PCA scores $`X_c V = U\Sigma`$ to machine precision (residual $`1.53 \times 10^{-15}`$).
3. **t-SNE**: High-dimensional conditional probabilities $`p_{j|i}`$ are defined via Gaussian kernels calibrated to perplexity $`\mathrm{Perp}(P_i) = 2^{H(P_i)}`$, while low-dimensional joint probabilities $`q_{ij}`$ use a 1-degree-of-freedom heavy-tailed $`t`$-distribution (Cauchy) to alleviate the crowding problem, minimizing $`KL(P \Vert Q) = \sum_{i \neq j} p_{ij}\log(p_{ij}/q_{ij})`$. Because this objective preserves local neighborhoods rather than global geometry, 1-NN error on 2D t-SNE (15.14%, accuracy 84.86%) is far lower than Minimum Distance error (33.55%, accuracy 66.45%).

---

## 11. Statistical Inference and Significance Framework

### 11.1 Finite-Sample Confidence Intervals

Correct test predictions follow $`K \sim \mathrm{Binomial}(n, p)`$ with standard error $`\mathrm{SE}(\hat{p}) = \sqrt{\hat{p}(1-\hat{p})/n}`$. At $`n = 1559, \hat{p} \approx 0.96`$, $`\mathrm{SE} \approx 0.50\text{ pp}`$ and the 95% CI $`\hat{p} \pm 1.96\thinspace \mathrm{SE}`$ spans roughly $`\pm 0.97\text{ pp}`$. CV-tuned RBF-SVM (96.79%, 50 errors, 95% CI `[95.92%, 97.67%]`) overlaps substantially with the 9-member ensemble (96.34%, 57 errors, 95% CI `[95.41%, 97.28%]`).

### 11.2 Paired McNemar's Test

Comparing two models $`A, B`$ on the same test set, let $`b`$ be samples missed only by $`A`$ and $`c`$ be samples missed only by $`B`$. The continuity-corrected McNemar statistic is

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c} \sim \chi^2_1.$$

- 1-NN vs. Textbook LDA + 1-NN: $`b = 130, c = 51, \chi^2 = 33.61, p = 6.72 \times 10^{-9}`$ (highly significant);
- CV-tuned RBF-SVM vs. 9-member ensemble: $`b = 6, c = 13, \chi^2 = 1.89, p = 0.1687`$ (not significant).

### 11.3 Spearman Rank Correlation and Multiple-Comparison Control

- **Spearman Rank Correlation**: $`\rho_s = 1 - \frac{6\sum d_i^2}{n(n^2 - 1)}`$ (for untied ranks; Pearson correlation on average ranks when ties exist), robust to right-skewed confusion counts. Across all 325 ISOLET letter pairs, $`\rho = -0.408, p = 1.83 \times 10^{-14}`$.
- **Multiple Comparisons**: Across $`m`$ independent tests at level $`\alpha`$, the family-wise false-positive probability is $`1 - (1 - \alpha)^m`$ (34% for $`m=8, \alpha=0.05`$). Accordingly, only $`p < 10^{-4}`$ is treated as strong statistical evidence.

---

## 12. Core Formula Reference

| Formula | Name | Role |
|---|---|---|
| $`w^{\mathsf T}\Sigma w = \mathrm{Var}(w^{\mathsf T}x)`$ | Projected variance quadratic form | Starting point for PCA / LDA |
| $`\Sigma w = \lambda w`$ | Standard eigenproblem | PCA principal directions |
| $`S_b w = \lambda S_w w`$ | Generalized eigenproblem | Fisher LDA discriminant directions |
| $`W^{\mathsf T} S_w W = I`$ | Within-class whitening | Equals Mahalanobis distance; aligns with Minimum Distance |
| $`S_t = S_w + S_b`$ | Total scatter decomposition | Separates unsupervised PCA from supervised LDA |
| $`\mathrm{rank}(S_b) \le c - 1`$ | Discriminant rank cap | 26 classes → at most 25 dimensions |
| $`\hat{S}_w = (1-\alpha)S_w + \alpha\frac{\mathrm{tr}(S_w)}{p}I`$ | Shrinkage covariance | Regularizes ill-conditioned $`S_w`$ ($`1.015 \times 10^5`$) |
| $`X_c = U\Sigma V^{\mathsf T}`$ | Singular Value Decomposition | Numerically stable PCA, works for $`p > n`$ |
| $`(1 + \sqrt{p/n})^2`$ | Marchenko–Pastur inflation | Explains PCA 95% dim rising with $`n`$ (166→170→173) |
| $`K(x, z) = \exp(-\gamma \lVert x - z \rVert^2)`$ | RBF kernel | Median-distance scaling removes dimension coupling |
| $`B = -\frac{1}{2} J D^{\odot 2} J`$ | Doubly centered Gram matrix | Classical MDS (equivalent to PCA) |
| $`\chi^2 = \frac{(\lvert b - c \rvert - 1)^2}{b + c}`$ | McNemar statistic | Paired significance test on shared test set |
| $`\rho_s = \mathrm{corr}(\mathrm{rank}(d), \mathrm{rank}(n))`$ | Spearman rank correlation | Robust centroid-distance vs. confusion correlation |

# Consolidated Paper Metrics / 论文数字总表（统一口径自动生成）

- Official speaker-disjoint split: train 6238 / test 1559; table entries report test error counts.
- Parametric transforms (PCA / K-L / LDA) are fitted on the training set only; MDS and t-SNE are fitted transductively on all samples.

## Representation × Classifier Matrix (Table 2) / 表示 × 分类器矩阵

| Representation / 表示 | Dim | 最小距离 | 1-NN | 5-NN | 线性SVM | RBF-SVM |
|---|---|---|---|---|---|---|
| 原特征 | 617 | 196 | 178 | 136 | 62 | 62 |
| PCA | 170 | 197 | 180 | 138 | 77 | 53 |
| KL均值鉴别选择 | 25 | 297 | 290 | 266 | 165 | 162 |
| KL均值鉴别压缩 | 25 | 91 | 99 | 83 | 94 | 81 |
| LDA | 25 | 91 | 99 | 83 | 94 | 81 |
| MDS | 2 | 1063 | 1160 | 1119 | 1054 | 1053 |
| t-SNE | 2 | 523 | 236 | 230 | 417 | 351 |

## Key Metrics / 其他核心指标

| Metric / 指标 | Value / 数值 |
|---|---|
| Raw 617D · Linear SVM / 原特征·线性SVM | 96.02% (62 err) |
| Raw 617D · 1-NN / 原特征·1-NN | 88.58% (178 err) |
| LDA 25D · Min-Dist / LDA·最小距离 | 94.16% (91 err) |
| PCA 170D · RBF-SVM (Table 2 best) | 96.60% (53 err) |
| CV-tuned RBF-SVM (C=10, c=2) | 96.79% |
| 9-member hard voting / 九成员投票 | 96.34% |
| Voting oracle upper bound / 投票理论上限 | 98.59% |
| Unseen-speaker drop: Linear SVM | -0.71 pp |
| Unseen-speaker drop: 1-NN | -3.56 pp |
| Random-split inflation: Linear SVM | +0.75 pp |
| Within-vowel error share (LDA Min-Dist) | 78.0% |
| Centroid dist ratio (within / cross) | 12.22 / 16.20 = 0.75 |
| Mean confusion ratio (within / cross) | 16.0x |
| Centroid dist vs. confusion (Spearman) | rho = -0.408, p = 1.83e-14 |

> Verification status: ALL CHECKS PASSED / 一致性核查全部通过。
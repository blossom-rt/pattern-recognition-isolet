# Representation × Classifier Matrix / 表示 × 分类器矩阵（ISOLET 官方划分）

- Official speaker-disjoint split / 官方划分: train 6238 (`isolet1+2+3+4.data`), test 1559 (`isolet5.data`).
- PCA / K-L / LDA are fitted on the training set only; MDS and t-SNE are fitted transductively on all 7797 samples.
- Cell values report **test error counts** (and accuracies) out of 1559 samples.

| Representation / 表示 (Dim) | Min-Dist / 最小距离 | 1-NN | 5-NN | Linear SVM / 线性SVM | RBF-SVM |
|---|---|---|---|---|---|
| 原特征 (617) | 196 (87.43%) | 178 (88.58%) | 136 (91.28%) | 62 (96.02%) | 62 (96.02%) |
| PCA (170) | 197 (87.36%) | 180 (88.45%) | 138 (91.15%) | 77 (95.06%) | 53 (96.60%) |
| KL均值鉴别选择 (25) | 297 (80.95%) | 290 (81.40%) | 266 (82.94%) | 165 (89.42%) | 162 (89.61%) |
| KL均值鉴别压缩 (25) | 91 (94.16%) | 99 (93.65%) | 83 (94.68%) | 94 (93.97%) | 81 (94.80%) |
| LDA (25) | 91 (94.16%) | 99 (93.65%) | 83 (94.68%) | 94 (93.97%) | 81 (94.80%) |
| MDS (2) | 1063 (31.82%) | 1160 (25.59%) | 1119 (28.22%) | 1054 (32.39%) | 1053 (32.46%) |
| t-SNE (2) | 523 (66.45%) | 236 (84.86%) | 230 (85.25%) | 417 (73.25%) | 351 (77.49%) |

## Numerical Equivalence & Regression Check / 数值等价性与回归自检（50/50 划分）

| Representation / 表示 | Dim | Min-Dist | 1-NN | Reference / 基准 | Pass / 通过 |
|---|---|---|---|---|---|
| 原特征 | 617 | 503 | 462 | 503/462 | Yes |
| PCA | 166 | 506 | 462 | 506/462 | Yes |
| KL均值鉴别选择 | 25 | 843 | 788 | 843/788 | Yes |
| KL均值鉴别压缩 | 25 | 254 | 256 | 254/256 | Yes |
| KL方差鉴别选择 | 25 | 2565 | 2691 | 2565/2691 | Yes |

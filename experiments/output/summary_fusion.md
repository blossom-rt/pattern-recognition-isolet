# Ensemble Voting & Error Correlation / 投票融合与错误相关性

- Official speaker-disjoint split / 官方划分: N_test = 1559, shrinkage LDA dim = 25.

## Individual Members / 单成员表现

| Member / 成员 | Accuracy / 准确率 |
|---|---|
| 线性SVM | 96.02% |
| RBF-SVM | 96.02% |
| RBF-SVM调参 | 96.79% |
| MLP | 95.19% |
| 随机森林 | 94.16% |
| 5-NN | 91.28% |
| LDA最近中心 | 94.55% |
| SVM@LDA | 93.39% |
| RBF@LDA | 95.51% |

## Hard-Voting Ensembles / 硬投票集成

| Ensemble / 组合 | Accuracy / 准确率 | All-Wrong Count | Oracle Upper Bound |
|---|---|---|---|
| 三强模型（同特征） | 96.02% | 39 | 97.50% |
| 四强模型（含调参） | 96.09% | 36 | 97.69% |
| 异质五模型（含LDA前端） | 95.89% | 27 | 98.27% |
| 去掉最弱者（八成员） | 96.22% | 26 | 98.33% |
| 全部九成员 | 96.34% | 22 | 98.59% |

## Pairwise Error Correlation / 错误相关性

| Pair / 成员对 | Shared Errors | Union | Jaccard | Disagreement Rate |
|---|---|---|---|---|
| 线性SVM vs RBF-SVM | 45 | 79 | 0.57 | 2.18% |
| 线性SVM vs MLP | 46 | 91 | 0.505 | 2.89% |
| RBF-SVM vs MLP | 50 | 87 | 0.575 | 2.37% |
| 线性SVM vs 随机森林 | 42 | 111 | 0.378 | 4.43% |
| 线性SVM vs 5-NN | 40 | 158 | 0.253 | 7.57% |

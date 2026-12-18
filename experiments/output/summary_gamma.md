# RBF Kernel Width vs. Dimensionality / 核宽度与特征维数的耦合

- Official split / 官方划分: train 6,238 / test 1,559; RBF-SVM.
- Dimension-invariant parameterization: `gamma = c / median(||x_i - x_j||^2)` computed on the training set.

## Best Kernel Width per Representation / 各表示最优核宽

| Representation / 表示 | Dim | Default `gamma='scale'` Equiv. `c` | Default Errors | Best `(C, c)` | Best Errors |
|---|---|---|---|---|---|
| 原特征 | 617 | 0.913 | 62 | (C=10, c=2) | 50 |
| PCA | 170 | 1.921 | 53 | (C=1, c=2) | 52 |
| LDA | 25 | 0.666 | 81 | (C=1, c=1) | 80 |

## Test Errors at Matched `c` (`C = 1`) / 同一 c 下的测试错数

| `c` | 原特征 | PCA | LDA |
|---|---|---|---|
| 0.1 | 94 | 92 | 83 |
| 0.5 | 60 | 65 | 81 |
| 1 | 62 | 61 | 80 |
| 2 | 53 | 52 | 85 |
| 5 | 53 | 54 | 89 |
| 10 | 162 | 120 | 112 |

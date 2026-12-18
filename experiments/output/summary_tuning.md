# Leakage-Free Hyperparameter Selection / 核参数选择口径检验

- Training-set 5-fold CV only; `gamma = c / median(d^2)` with training `median(d^2) = 222.4389`.

## Grid Search Results / 网格搜索结果

| `C` | `c` | Train 5-Fold CV | Test Accuracy | Test Errors |
|---|---|---|---|---|
| 1 | 0.5 | 95.38% ± 0.63% | 96.15% | 60 |
| 1 | 1 | 96.09% ± 0.54% | 96.02% | 62 |
| 1 | 2 | 96.47% ± 0.43% | 96.60% | 53 |
| 1 | 5 | 95.93% ± 0.50% | 96.60% | 53 |
| 3 | 0.5 | 96.57% ± 0.37% | 96.34% | 57 |
| 3 | 1 | 97.10% ± 0.15% | 96.79% | 50 |
| 3 | 2 | 97.32% ± 0.13% | 96.92% | 48 |
| 3 | 5 | 96.43% ± 0.55% | 96.54% | 54 |
| 10 | 0.5 | 97.08% ± 0.27% | 96.60% | 53 |
| 10 | 1 | 97.35% ± 0.11% | 96.60% | 53 |
| 10 | 2 | 97.39% ± 0.12% | 96.79% | 50 |
| 10 | 5 | 96.43% ± 0.55% | 96.54% | 54 |

## Conclusions / 结论

- CV-selected (`C=10, c=2`): **96.79%** (50 errors).
- Oracle test-set best (`C=3, c=2`): 96.92% (48 errors).
- Default `gamma='scale'` RBF-SVM: 96.02% (62 errors).

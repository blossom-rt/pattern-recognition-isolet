# Error Structure Analysis / 错误结构分析（ISOLET 官方划分，N_test = 1559）

- Vowel groups / 元音分组: /eɪ/ AHJK; /iː/ BCDEGPTVZ; /ɛ/ FLMNSX; /aɪ/ IY; /oʊ/ O; /juː/ QU; /ɑːr/ R; /w/ W.

## Within-Vowel vs. Cross-Group Errors / 分组错误统计

| Classifier / 分类器 | Total Errors | Within-Vowel | Cross-Group | Within-Vowel Share |
|---|---|---|---|---|
| 最小距离 | 91 | 71 | 20 | 78.0% |
| 1-NN | 99 | 81 | 18 | 81.8% |
| RBF-SVM | 81 | 66 | 15 | 81.5% |

## Pairwise Geometry (325 Unordered Class Pairs) / 类对级统计

- Mean LDA centroid distance: within-vowel 12.22, cross-group 16.20, ratio **0.75**.
- Mean confusion per pair: within-vowel 1.203, cross-group 0.075, ratio **16.0×**.
- Spearman rank correlation: $\rho =$ **-0.408**, $p =$ 1.83e-14.

## Top-8 Most Confusable Pairs / 最易混类对

| Pair / 类对 | LDA Centroid Dist | Confusions | Same Vowel Group |
|---|---|---|---|
| M–N | 6.80 | 15 | Yes |
| B–E | 5.83 | 10 | Yes |
| P–T | 6.97 | 6 | Yes |
| B–V | 6.36 | 4 | Yes |
| F–S | 9.23 | 4 | Yes |
| D–E | 7.05 | 4 | Yes |
| V–Z | 10.57 | 4 | Yes |
| G–T | 7.16 | 3 | Yes |

> Figure / 配图: `error-structure.png`.

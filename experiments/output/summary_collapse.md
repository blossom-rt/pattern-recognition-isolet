# Vowel-Group Collapse Experiment / 元音组合并对照实验

- Official split / 官方划分: test 1559.
- Vowel groups / 元音分组: /eɪ/ A H J K; /iː/ B C D E G P T V Z; /ɛ/ F L M N S X; /aɪ/ I Y; /oʊ/ O; /juː/ Q U; /ɑːr/ R; /w/ W.

| Pipeline / 流水线 | 26-Class / 26 类 | Post-hoc 8-Group (No Retrain) / 折算到 8 组 | Retrained 8-Group / 按 8 组重训 |
|---|---|---|---|
| LDA 前端 + 最小距离 | 94.55% (85 err) | 98.65% (21 err) | 98.65% (21 err) |
| LDA 前端 + 1-NN | 94.55% (85 err) | 98.85% (18 err) | 98.72% (20 err) |
| 617 维原特征 + 1-NN | 88.58% (178 err) | 98.33% (26 err) | 98.33% (26 err) |
| 617 维原特征 + RBF-SVM | 96.02% (62 err) | 99.42% (9 err) | 99.68% (5 err) |

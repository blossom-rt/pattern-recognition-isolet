# Speaker Generalization & Split Protocol / 说话人因素分析

- `isolet1+2+3+4.data`: 120 speakers (3118 complete 2-rep pairs); `isolet5.data`: 30 speakers.

| Split Protocol / 划分方式 | Linear SVM / 线性SVM | 1-NN |
|---|---|---|
| Intra-speaker / 说话人内 (rep 1 → rep 2) | 96.22% | 90.28% |
| Cross-speaker / 同训陌生人 (same train → isolet5) | 95.51% | 86.72% |
| Official split / 官方划分 (speaker-disjoint) | 96.02% | 88.58% |
| Random 80/20 / 随机划分 (5 seeds) | 96.77% ± 0.30% | 88.23% ± 0.55% |

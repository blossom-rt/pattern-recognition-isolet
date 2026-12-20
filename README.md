# Error Structure and Representation Redundancy in Isolated-Letter Speech Recognition (ISOLET)

[English](README.md) | [简体中文](README_zh.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Docs License: CC BY 4.0](https://img.shields.io/badge/Docs%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

> **TL;DR**: On the UCI ISOLET benchmark (7,797 samples, 617 acoustic features, 26 spoken English letters, official speaker-disjoint split), switching representations, upgrading classifiers, or building 9-member ensembles all stall near **~96%**. Through controlled experiments—representation × classifier matrix, dimension-invariant kernel width analysis, leakage-free training-set 5-fold CV, McNemar tests, error-correlation analysis, and an 8-group vowel-collapse intervention—this project shows that **the bottleneck is intrinsic phonetic class separability within same-vowel confusable groups (e.g., M–N, B–E, P–T), not feature representation or classifier capacity**.

---

## Key Findings

1. **Representation is not the bottleneck**
   - Compressing 617D raw features to a **25D LDA discriminant subspace** ($`c - 1 = 25`$) improves distance-based classifiers (1-NN: 178 → 99 errors; Minimum Distance: 196 → 91 errors) and, with shrinkage covariance estimation (correcting $`\kappa(S_w) = 1.015 \times 10^5`$), trails 617D SVM by only **0.51 percentage points**.
   - The apparent gain of PCA 170D + RBF-SVM (53 vs. 62 errors) is a **kernel-scale artifact** of `gamma='scale'` drifting with feature dimension; once kernel width is normalized by the training-set median squared distance ($`\gamma = c / \text{median}(\lVert x_i - x_j \rVert^2)`$), raw 617D reaches 50 errors as well.

2. **Classifier capacity and ensembling are not the bottleneck**
   - Training-set 5-fold CV for RBF-SVM yields **96.79%** (50 errors) on a single test evaluation; even oracle test-set selection adds only 2 samples (+0.13 pp).
   - A 9-member heterogeneous hard-voting ensemble (6 classifiers on 617D + 3 LDA-frontend pipelines) scores **96.34%** (57 errors), trailing the tuned single RBF-SVM by 0.45 pp (McNemar $`p = 0.17`$, not significant). Pairwise error Jaccard similarity among Linear SVM, RBF-SVM, and MLP reaches **0.51–0.58**, leaving little complementary headroom.

3. **Class separability within vowel groups is the bottleneck**
   - Across three distinct classifier families, **~80%** of errors fall inside the same vowel group: Minimum Distance **78.0%**, 1-NN **81.8%**, RBF-SVM **81.5%**.
   - Across all $`\binom{26}{2} = 325`$ letter pairs, LDA centroid distance correlates strongly with confusion count (Spearman $`\rho = -0.408`$, $`p = 1.83 \times 10^{-14}`$), and average pairwise confusion is **16.0× higher** within vowel groups (59 pairs) than across groups (266 pairs).
   - Collapsing the 26 letters into **8 vowel groups** and retraining the exact same pipelines drives accuracy near saturation:
     - Shrinkage LDA + Minimum Distance: **94.55% → 98.65%**
     - Raw 617D + 1-NN: **88.58% → 98.33%** (+152 test samples)
     - Raw 617D + RBF-SVM: **96.02% → 99.42%**

---

## Main Results (Official Speaker-Disjoint Split: 6,238 Train / 1,559 Test)

### Table 1: Test Errors across Representations × Classifiers (out of 1,559)

| Representation | Dim | Min-Dist | 1-NN | Linear SVM | RBF-SVM | Best Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| Raw Features | 617 | 196 | 178 | **62** | **62** | 96.02 |
| PCA (95% var) | 170 | 197 | 180 | 77 | **53*** | 96.60 |
| LDA (textbook) | 25 | 91 | 99 | 94 | **81** | 94.80 |
| MDS (classical) | 2 | 1063 | 1160 | 1054 | **1053** | 32.46 |
| t-SNE (`perplexity=30`) | 2 | 523 | **236** | 417 | 351 | 84.86 |

*\*The 53 errors on PCA + RBF-SVM stem from `gamma='scale'` scaling with dimension; see [`experiments/experiment_gamma.py`](experiments/experiment_gamma.py) and [`experiments/output/summary_gamma.md`](experiments/output/summary_gamma.md).*

### Visual Summary

| Dimension Sweep (PCA vs. LDA) | Error Structure by Vowel Group |
|---|---|
| ![Dimension Sweep](experiments/output/dims-vs-accuracy.png) | ![Error Structure](experiments/output/error-structure.png) |

---

## Repository Structure

```text
pattern-recognition-isolet/
├── README.md                          # English documentation (this file)
├── README_zh.md                       # Chinese documentation
├── LICENSE                            # MIT (code) + CC BY 4.0 (paper & docs)
├── CITATION.cff                       # Citation metadata
├── requirements.txt                   # Python dependencies
├── paper/
│   └── paper.pdf                      # Full 2-page technical report (Chinese)
├── experiments/
│   ├── common.py                      # Shared data loader, KL/PCA/LDA, classifiers, plotting
│   ├── experiment_matrix.py           # 7 representations × 5 classifiers + dimension sweep
│   ├── experiment_figures.py          # Generates dims-vs-accuracy.png & pca2d-centroids.png
│   ├── experiment_error.py            # Vowel-group confusion, centroid distance, error-structure.png
│   ├── experiment_gamma.py            # Dimension-invariant RBF kernel width control
│   ├── experiment_tuning.py           # 5-fold training-set CV hyperparameter selection
│   ├── experiment_fusion.py           # 9-member voting ensemble & Jaccard error correlation
│   ├── experiment_significance.py     # 95% CIs & paired McNemar tests
│   ├── experiment_collapse.py         # 26-class → 8-vowel-group collapse intervention
│   ├── experiment_speaker.py          # Speaker-disjoint vs. intra-speaker / random split analysis
│   ├── verify_all.py                  # Cross-script consistency & independent recomputation checks
│   ├── run_all.py                     # End-to-end reproduction runner
│   ├── isolet/
│   │   └── README.md                  # UCI ISOLET #54 download & checksum guide
│   └── output/
│       ├── results_*.json             # Structured JSON outputs for all experiments
│       ├── summary_*.md               # Bilingual technical summaries
│       ├── dims-vs-accuracy.png       # Paper Fig. 1
│       ├── error-structure.png        # Paper Fig. 2
│       └── pca2d-centroids.png        # Supplementary 2D PCA centroid map
├── docs/                              # Bilingual technical notes (English & Chinese)
│   ├── math-from-scratch.md           # Linear algebra, PCA, LDA & whitening intuition (EN / _zh.md)
│   ├── math-foundations.md            # Formal derivations: KL, Fisher LDA, SVM, MDS, t-SNE (EN / _zh.md)
│   └── methods-and-faq.md             # Experimental design, statistical rigor & FAQ (EN / _zh.md)
└── scripts/
    └── download_data.py               # Cross-platform UCI ISOLET dataset downloader
```

---

## Quick Start & Reproduction

### 1. Install Dependencies

```bash
git clone https://github.com/blossom-rt/pattern-recognition-isolet.git
cd pattern-recognition-isolet
pip install -r requirements.txt
```

### 2. Download the UCI ISOLET Dataset

Raw `.data` files (~38.7 MB) are excluded from Git. Download them automatically via:

```bash
python scripts/download_data.py
```

Or download manually from [UCI Machine Learning Repository (ISOLET #54)](https://archive.ics.uci.edu/dataset/54/isolet) and place `isolet1+2+3+4.data` and `isolet5.data` inside `experiments/isolet/`. See [`experiments/isolet/README.md`](experiments/isolet/README.md) for verification details.

### 3. Run Verification or Full Reproduction

```bash
# Quick consistency check against archived JSON results (~3s)
python experiments/verify_all.py

# Full end-to-end reproduction of all experiments, figures, and verification
python experiments/run_all.py
```

---

## Companion Technical Notes (`docs/`)

- [`docs/math-from-scratch.md`](docs/math-from-scratch.md) ([中文](docs/math-from-scratch_zh.md)): Intuitive walkthrough of covariance, eigendecomposition, PCA, LDA whitening, and shrinkage regularization.
- [`docs/math-foundations.md`](docs/math-foundations.md) ([中文](docs/math-foundations_zh.md)): Rigorous derivations of K-L transform, Fisher criterion, generalized eigenproblems, SVM dual/RBF kernel, classical MDS, t-SNE, and McNemar's test.
- [`docs/methods-and-faq.md`](docs/methods-and-faq.md) ([中文](docs/methods-and-faq_zh.md)): End-to-end experimental protocol, methodological safeguards against data leakage, and technical Q&A.

---

## License & Citation

- **Code** (`experiments/`, `scripts/`): [MIT License](LICENSE).
- **Paper & Documentation** (`paper/`, `docs/`, `README*.md`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Dataset**: ISOLET was created by Ron Cole and Mark Fanty (1991) and is hosted at the UCI ML Repository ([DOI: 10.24432/C51G69](https://doi.org/10.24432/C51G69)) under CC BY 4.0.

See [`CITATION.cff`](CITATION.cff) for citation metadata.

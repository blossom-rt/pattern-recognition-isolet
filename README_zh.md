# 孤立字母语音识别的误差结构与表示冗余（ISOLET）

[English](README.md) | [简体中文](README_zh.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Docs License: CC BY 4.0](https://img.shields.io/badge/Docs%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

> **核心结论**：在 UCI ISOLET 基准数据集（7797 样本、617 维声学特征、26 个英文字母、官方说话人不重叠划分）上，换特征表示、换分类器、调超参或做九成员集成投票，测试准确率均停滞在 **~96%** 附近。本项目通过**表示 × 分类器矩阵实验、维数无关核宽对照、训练集内交叉验证、McNemar 显著性检验、错误相关性分析与元音组合并对照实验**证明：**瓶颈在于同元音组内字母的固有类别可分性（如 M–N、B–E、P–T），而非特征表示能力或分类器容量。**

---

## 核心发现

1. **表示不是瓶颈**
   - 将 617 维原特征压缩至 **25 维 LDA 判别子空间**（$`c - 1 = 25`$）后，基于欧氏距离的弱分类器显著改善（1-NN 由 178 错降至 99 错，最小距离由 196 错降至 91 错）；改用收缩协方差估计修正类内散布矩阵的病态条件数（$`\kappa(S_w) = 1.015 \times 10^5`$）后，25 维判别子空间与 617 维原特征仅相差 **0.51 个百分点**。
   - PCA 170 维 + RBF-SVM 的 53 错并非降维收益，而是 `sklearn` 默认 `gamma='scale'` 随特征维数漂移导致的**核宽耦合效应**；按训练集中位平方距离归一核宽（$`\gamma = c / \text{median}(\lVert x_i - x_j \rVert^2)`$）后，617 维原特征同样可达 50 错。

2. **分类器容量与集成不是瓶颈**
   - 严格只在 6238 个训练样本上做 5 折交叉验证选参后，RBF-SVM 在测试集上单次评估即得 **96.79%**（50 错）；即使直接用测试集硬挑也仅多对 2 个样本（+0.13 个百分点）。
   - 九成员异质硬投票（6 种 617 维分类器 + 3 种 LDA 前端流水线）得 **96.34%**（57 错），比选参单模型低 0.45 个百分点（McNemar 检验 $`p = 0.17`$，不显著）。线性 SVM、RBF-SVM 与 MLP 两两错误的 Jaccard 相似系数达 **0.51–0.58**，成员在同一批难样本上同时出错，投票互补空间有限。

3. **类别可分性（同元音组内细分）是瓶颈**
   - 三类机制迥异的分类器给出高度一致的误差分布：最小距离 **78.0%**、1-NN **81.8%**、RBF-SVM **81.5%** 的错误均落在同一元音组内。
   - 在全部 $`\binom{26}{2} = 325`$ 个无序类对中，LDA 空间类质心距离与混淆次数呈显著负相关（Spearman $`\rho = -0.408`$，$`p = 1.83 \times 10^{-14}`$），同元音组内每对平均混淆次数是跨组类对的 **16.0 倍**（同组 59 对、跨组 266 对）。
   - 将 26 类按元音合并为 **8 组** 并重训同一套流水线后，各模型均逼近饱和：
     - 收缩 LDA 前端 + 最小距离：**94.55% → 98.65%**
     - 617 维原特征 + 1-NN：**88.58% → 98.33%**（多认对 152 个样本）
     - 617 维原特征 + RBF-SVM：**96.02% → 99.42%**

---

## 主实验结果（官方说话人不重叠划分：训练 6238 / 测试 1559）

### 表 1：各表示在四种分类器下的测试错数（共 1559 个样本）

| 表示 | 维数 | 最小距离 | 1-NN | 线性 SVM | RBF-SVM | 最好准确率（%） |
|---|---:|---:|---:|---:|---:|---:|
| 原特征 | 617 | 196 | 178 | **62** | **62** | 96.02 |
| PCA（95% 方差） | 170 | 197 | 180 | 77 | **53*** | 96.60 |
| LDA（教科书实现） | 25 | 91 | 99 | 94 | **81** | 94.80 |
| MDS（古典尺度法） | 2 | 1063 | 1160 | 1054 | **1053** | 32.46 |
| t-SNE（`perplexity=30`） | 2 | 523 | **236** | 417 | 351 | 84.86 |

*\*PCA 行 RBF-SVM 的 53 错源于默认 `gamma='scale'` 随维数变化，详见 [`experiments/experiment_gamma.py`](experiments/experiment_gamma.py) 与 [`experiments/output/summary_gamma.md`](experiments/output/summary_gamma.md)。*

### 核心结果图

| 维数扫描（PCA vs. LDA） | 元音组错误结构 |
|---|---|
| ![维数扫描](experiments/output/dims-vs-accuracy.png) | ![错误结构](experiments/output/error-structure.png) |

---

## 仓库目录结构

```text
pattern-recognition-isolet/
├── README.md                          # 英文主说明
├── README_zh.md                       # 中文完整说明（本文件）
├── LICENSE                            # MIT（代码）+ CC BY 4.0（论文与文档）
├── CITATION.cff                       # 标准学术引用元数据
├── requirements.txt                   # Python 依赖
├── paper/
│   └── paper.pdf                      # 2 页双栏技术报告定稿（PDF）
├── experiments/
│   ├── common.py                      # 统一数据加载、KL/PCA/LDA、分类器与绘图样式
│   ├── experiment_matrix.py           # 7 种表示 × 5 种分类器矩阵与维数扫描
│   ├── experiment_figures.py          # 生成 dims-vs-accuracy.png 与 pca2d-centroids.png
│   ├── experiment_error.py            # 元音组混淆分析、质心距离相关性与 error-structure.png
│   ├── experiment_gamma.py            # 维数无关 RBF 核宽对照实验
│   ├── experiment_tuning.py           # 训练集内 5 折交叉验证超参选择
│   ├── experiment_fusion.py           # 九成员硬投票与错误 Jaccard 相关性
│   ├── experiment_significance.py     # 95% 置信区间与配对 McNemar 检验
│   ├── experiment_collapse.py         # 26 类合并为 8 元音组的对照实验
│   ├── experiment_speaker.py          # 说话人因素分析（说话人内 / 陌生人 / 官方 / 随机划分）
│   ├── verify_all.py                  # 跨脚本一致性核查与独立复算
│   ├── run_all.py                     # 一键端到端复现与核查入口
│   ├── isolet/
│   │   └── README.md                  # UCI ISOLET #54 数据获取与校验说明
│   └── output/
│       ├── results_*.json             # 8 份结构化实验结果
│       ├── summary_*.md               # 中英双语技术结果摘要
│       ├── dims-vs-accuracy.png       # 论文图 1
│       ├── error-structure.png        # 论文图 2
│       └── pca2d-centroids.png        # 补充图：二维 PCA 类中心分布
├── docs/                              # 配套中英双语技术文档（默认英文，*_zh.md 为中文）
│   ├── math-from-scratch_zh.md        # 数学通俗篇：方差、协方差、PCA、LDA 白化与收缩估计（EN: math-from-scratch.md）
│   ├── math-foundations_zh.md         # 数学推导篇：KL 变换、Fisher 准则、SVM、MDS、t-SNE 与检验（EN: math-foundations.md）
│   └── methods-and-faq_zh.md          # 实验方法论、防泄漏口径与技术 FAQ（EN: methods-and-faq.md）
└── scripts/
    └── download_data.py               # 跨平台 UCI ISOLET 数据集自动下载脚本
```

---

## 快速复现指南

### 1. 安装依赖

```bash
git clone https://github.com/blossom-rt/pattern-recognition-isolet.git
cd pattern-recognition-isolet
pip install -r requirements.txt
```

### 2. 获取 UCI ISOLET 数据集

原始 `.data` 文件约 38.7 MB，未纳入 Git 版本控制。运行脚本自动下载并解压到 `experiments/isolet/`：

```bash
python scripts/download_data.py
```

也可手动从 [UCI Machine Learning Repository (ISOLET #54)](https://archive.ics.uci.edu/dataset/54/isolet) 下载，将 `isolet1+2+3+4.data` 与 `isolet5.data` 放入 `experiments/isolet/`（校验方式见 [`experiments/isolet/README.md`](experiments/isolet/README.md)）。

### 3. 运行一致性核查或完整复现

```bash
# 仅运行跨脚本一致性核查与独立锚点复算（约 3 秒）
python experiments/verify_all.py

# 按序运行全部实验、重新出图并执行最终一致性核查
python experiments/run_all.py
```

---

## 配套技术文档（`docs/`）

- [`docs/math-from-scratch_zh.md`](docs/math-from-scratch_zh.md)（[English](docs/math-from-scratch.md)）：从零讲透方差、协方差矩阵、特征分解、PCA、LDA 白化及收缩正则化。
- [`docs/math-foundations_zh.md`](docs/math-foundations_zh.md)（[English](docs/math-foundations.md)）：系统推导 KL 变换、Fisher 准则与广义特征值问题、SVM 对偶与核方法、古典 MDS、t-SNE 及 McNemar 检验。
- [`docs/methods-and-faq_zh.md`](docs/methods-and-faq_zh.md)（[English](docs/methods-and-faq.md)）：完整实验设计口径、防数据泄漏规范与常见技术问题解答。

---

## 许可协议与引用

- **代码**（`experiments/`、`scripts/`）：采用 [MIT License](LICENSE)。
- **论文与技术文档**（`paper/`、`docs/`、`README*.md`）：采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- **数据集**：ISOLET 由 Ron Cole 与 Mark Fanty（1991）采集并公开于 UCI ML Repository（[DOI: 10.24432/C51G69](https://doi.org/10.24432/C51G69)），遵循 CC BY 4.0 协议。

引用元数据见 [`CITATION.cff`](CITATION.cff)。

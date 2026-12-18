# 数学基础详解

[English](math-foundations.md) | [简体中文](math-foundations_zh.md)

本文档与 [`methods-and-faq_zh.md`](methods-and-faq_zh.md) 互补：前者侧重实验设计与方法论，本文档聚焦本项目所涉全部数学公式的严谨推导、成立前提与失效边界。

---

## 1. 整体数学脉络

本项目涉及的数学工具沿一条清晰的主线串联：

$$\text{数据矩阵 } X \enspace \longrightarrow\enspace  \text{协方差/散布矩阵} \enspace \longrightarrow\enspace  \text{特征值/奇异值分解} \enspace \longrightarrow\enspace  \text{新坐标与白化} \enspace \longrightarrow\enspace  \text{距离与分类} \enspace \longrightarrow\enspace  \text{统计检验}$$

具体覆盖五个模块：
1. **线性代数**：协方差矩阵、对称矩阵谱分解、二次型、奇异值分解（SVD）。
2. **约束优化**：拉格朗日乘子法与广义瑞利商。
3. **概率与决策理论**：多元高斯分布、贝叶斯最小错误率决策。
4. **核方法**：SVM 对偶问题、KKT 条件与 RBF 核尺度分析。
5. **统计推断**：二项分布置信区间、配对 McNemar 检验、Spearman 秩相关与多重比较。

---

## 2. 向量、距离与协方差矩阵

### 2.1 欧氏距离的隐含假设

对 $`x, y \in \mathbb{R}^p`$，平方欧氏距离为

$$\lVert x - y \rVert^2 = \sum_{k=1}^{p} (x_k - y_k)^2.$$

欧氏距离对所有维度**等权求和**，隐含“各维同尺度、同重要且相互独立”的假设。当各维方差跨越多个数量级时，高方差维度会完全主导距离计算（例如未白化的 K-L 均值鉴别选择）。

### 2.2 协方差矩阵与高维估计困境

对随机向量 $`x \in \mathbb{R}^p`$（均值 $`\mu = E[x]`$），协方差矩阵定义为

$$\Sigma = E\big[(x - \mu)(x - \mu)^{\mathsf T}\big] \in \mathbb{R}^{p \times p}.$$

- 对角元为各维方差，非对角元为两两协方差；
- $`\Sigma`$ 实对称且半正定：对任意 $`w \in \mathbb{R}^p`$，$`w^{\mathsf T}\Sigma w = \mathrm{Var}(w^{\mathsf T}x) \ge 0`$。

$`p \times p`$ 对称矩阵含 $`p(p+1)/2`$ 个独立参数。当 $`p = 617`$ 时独立参数达 **190,653 个**，而官方训练集仅 $`n = 6238`$ 个样本。参数量远超样本量是类内散布矩阵病态（条件数 $`\sim 10^5`$）与需要收缩正则化的根本原因。

### 2.3 投影方差恒等式

对任意投影方向 $`w \in \mathbb{R}^p`$：

$$\mathrm{Var}(w^{\mathsf T}x) = E\big[(w^{\mathsf T}(x - \mu))^2\big] = w^{\mathsf T} E\big[(x - \mu)(x - \mu)^{\mathsf T}\big] w = w^{\mathsf T}\Sigma w.$$

该恒等式将“寻找最大方差方向”直接转化为“最大化二次型”。几何上，$`w^{\mathsf T}\Sigma w = c`$ 定义一个以原点为中心的超椭球，其主轴方向为 $`\Sigma`$ 的特征向量，半轴长正比于 $`\sqrt{\lambda_i}`$。

---

## 3. 谱分解与 PCA 推导

### 3.1 实对称矩阵谱定理

因 $`\Sigma`$ 实对称半正定，存在正交矩阵 $`U`$（$`U^{\mathsf T}U = I`$）与对角阵 $`\Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_p)`$ 满足

$$\Sigma = U\Lambda U^{\mathsf T}, \qquad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p \ge 0.$$

核心性质：
1. $`\sum_{i=1}^p \lambda_i = \mathrm{tr}(\Sigma) = \sum_{k=1}^p \mathrm{Var}(x_k)`$（特征值之和等于总方差）；
2. 非零特征值个数等于 $`\mathrm{rank}(\Sigma)`$；
3. 特征向量两两正交，构成一组无相关性的新坐标基。

### 3.2 拉格朗日乘子法推导最大方差方向

在单位长度约束 $`\lVert w \rVert^2 = w^{\mathsf T}w = 1`$ 下最大化 $`w^{\mathsf T}\Sigma w`$，构造拉格朗日函数：

$$L(w, \lambda) = w^{\mathsf T}\Sigma w - \lambda(w^{\mathsf T}w - 1).$$

令梯度为零：

$$\frac{\partial L}{\partial w} = 2\Sigma w - 2\lambda w = 0 \implies \Sigma w = \lambda w.$$

左乘 $`w^{\mathsf T}`$ 得 $`w^{\mathsf T}\Sigma w = \lambda w^{\mathsf T}w = \lambda`$。故最大方差在最大特征值 $`\lambda_1`$ 对应的特征向量 $`u_1`$ 处取得。逐次添加正交约束 $`w^{\mathsf T}u_j = 0`$（$`j < k`$），归纳可得前 $`d`$ 个主成分方向即 $`u_1, \dots, u_d`$。

累计方差贡献率定义为

$$r(d) = \frac{\sum_{i=1}^{d}\lambda_i}{\sum_{i=1}^{p}\lambda_i}.$$

在 ISOLET 官方训练集（$`n = 6238`$）上，满足 $`r(d) \ge 0.95`$ 的最小维数为 $`d = 170`$。

---

## 4. 白化与马氏距离

### 4.1 白化变换构造

对对称正定类内散布矩阵 $`S_w = U\Lambda U^{\mathsf T}`$，定义白化矩阵

$$W = U\Lambda^{-1/2}, \qquad \Lambda^{-1/2} = \mathrm{diag}(\lambda_1^{-1/2}, \dots, \lambda_p^{-1/2}).$$

则变换后坐标 $`z = W^{\mathsf T}x`$ 的类内散布矩阵变为单位阵：

$$W^{\mathsf T} S_w W = \Lambda^{-1/2} U^{\mathsf T} (U\Lambda U^{\mathsf T}) U\Lambda^{-1/2} = I.$$

### 4.2 白化空间中的欧氏距离等价于马氏距离

对任意样本 $`x`$ 与类中心 $`\mu_i`$：

$$\lVert W^{\mathsf T}(x - \mu_i) \rVert^2 = (x - \mu_i)^{\mathsf T} W W^{\mathsf T} (x - \mu_i) = (x - \mu_i)^{\mathsf T} S_w^{-1} (x - \mu_i).$$

右端即为以 $`S_w`$ 为协方差的**平方马氏距离**。白化本质上将原空间中的椭球类分布各向同性化为单位球，从而使最小距离分类器隐含的球形等协方差假设得以成立（ISOLET 上最小距离准确率由 617 维原空间的 87.43% 升至 25 维白化 LDA 空间的 94.16%）。

### 4.3 数值实现注意事项：$`S_w`$ 归一 vs. 欧氏单位范数归一

`scipy.linalg.eigh(S_b, S_w)` 返回的广义特征向量已按 $`w^{\mathsf T} S_w w = 1`$ 归一化（保持白化）。若额外对各列除以欧氏范数 $`\lVert w \rVert_2`$，将破坏白化性质并使欧氏距离失真。保留 $`w^{\mathsf T}S_w w = 1`$ 后，教科书 LDA 与“先白化再对 $`S_b'`$ 做 K-L 变换（K-L 均值鉴别压缩）”在 5 种分类器上的测试错数逐位一致（91 / 99 / 83 / 94 / 81）。

---

## 5. 散布矩阵与 LDA 维数上限 $`c - 1`$

### 5.1 全方差分解

记第 $`i`$ 类先验概率为 $`P_i`$、类均值为 $`\mu_i`$、总均值为 $`\mu = \sum_{i=1}^c P_i \mu_i`$，定义总散布 $`S_t`$、类间散布 $`S_b`$ 与类内散布 $`S_w`$：

$$S_b = \sum_{i=1}^{c} P_i (\mu_i - \mu)(\mu_i - \mu)^{\mathsf T}, \qquad S_w = \sum_{i=1}^{c} P_i E\big[(x - \mu_i)(x - \mu_i)^{\mathsf T} \mid x \in \omega_i\big].$$

将 $`x - \mu = (x - \mu_i) + (\mu_i - \mu)`$ 代入 $`S_t`$ 并利用 $`E[x - \mu_i \mid x \in \omega_i] = 0`$，交叉项消失，得到全方差分解：

$$S_t = S_w + S_b.$$

PCA 仅分解 $`S_t`$（无监督），而 LDA 最大化 $`S_b`$ 相对 $`S_w`$ 的比值（有监督）。

### 5.2 $`\mathrm{rank}(S_b) \le c - 1`$ 证明

$`S_b`$ 是 $`c`$ 个秩一矩阵 $`P_i(\mu_i - \mu)(\mu_i - \mu)^{\mathsf T}`$ 的和。由于向量组 $`\{\mu_i - \mu\}_{i=1}^c`$ 满足线性约束

$$\sum_{i=1}^{c} P_i(\mu_i - \mu) = \sum_{i=1}^{c} P_i\mu_i - \Big(\sum_{i=1}^{c} P_i\Big)\mu = 0,$$

其张成的子空间维数至多为 $`c - 1`$，故 $`\mathrm{rank}(S_b) \le c - 1`$。因此广义特征方程 $`S_b w = \lambda S_w w`$ 至多存在 $`c - 1`$ 个非零广义特征值。对 $`c = 26`$ 类字母，非零鉴别方向上限恒为 **25 维**，与原始特征维数无关。

---

## 6. Fisher 准则与收缩协方差估计

### 6.1 广义瑞利商与广义特征值问题

Fisher 判据

$$J(w) = \frac{w^{\mathsf T} S_b w}{w^{\mathsf T} S_w w}$$

对非零标量缩放不变（$`J(kw) = J(w)`$），故可固定分母 $`w^{\mathsf T} S_w w = 1`$，构造拉格朗日函数：

$$L(w, \lambda) = w^{\mathsf T} S_b w - \lambda(w^{\mathsf T} S_w w - 1) \implies S_b w = \lambda S_w w.$$

### 6.2 避免显式求逆与 Ledoit–Wolf 收缩

在 ISOLET 训练集上，$`\kappa(S_w) = \lambda_{\max}(S_w)/\lambda_{\min}(S_w) = 1.015 \times 10^5`$。显式计算 $`S_w^{-1} S_b`$ 会放大极小特征值方向上的估计误差。工程实现应：
1. 直接求解广义特征值问题（Cholesky 分解 $`S_w = LL^{\mathsf T}`$，等价于对称矩阵 $`L^{-1} S_b L^{-\mathsf T}`$ 的标准特征分解）；
2. 对病态 $`S_w`$ 施加保迹收缩估计：

$$\hat{S}_w = (1 - \alpha) S_w + \alpha \frac{\mathrm{tr}(S_w)}{p} I, \qquad \alpha \in [0, 1].$$

该变换保持总类内方差 $`\mathrm{tr}(\hat{S}_w) = \mathrm{tr}(S_w)`$ 不变，同时抬升极小特征值、显著降低条件数。

---

## 7. 奇异值分解（SVD）与高维样本量效应

对中心化数据矩阵 $`X_c \in \mathbb{R}^{n \times p}`$ 作奇异值分解 $`X_c = U\Sigma V^{\mathsf T}`$，则样本协方差满足

$$\frac{1}{n} X_c^{\mathsf T} X_c = V \Big(\frac{1}{n}\Sigma^2\Big) V^{\mathsf T}.$$

右奇异向量 $`V`$ 即 PCA 主方向，$`\sigma_i^2/n`$ 即协方差特征值，主成分得分为 $`X_c V = U\Sigma`$。由于 $`\mathbf{1}^{\mathsf T} X_c = 0`$，必有 $`\mathrm{rank}(X_c) \le \min(n - 1, p)`$；当 $`p > n`$ 时通过 SVD 或分解 $`n \times n`$ Gram 矩阵 $`X_c X_c^{\mathsf T}`$ 可将复杂度从 $`O(p^3)`$ 降至 $`O(n^3)`$。

### 样本量增加反而推高 PCA 95% 维数的机理

随机矩阵理论（Marchenko–Pastur 律）表明，当 $`p/n`$ 不可忽略时，样本协方差矩阵最大特征值存在近似上偏因子 $`(1 + \sqrt{p/n})^2`$。对 ISOLET（$`p = 617`$）：

| 拟合样本数 $`n`$ | $`p/n`$ | 上偏因子 $`(1+\sqrt{p/n})^2`$ | 95% 方差所需维数 |
|---:|---:|---:|---:|
| 3898（50/50 划分） | 0.158 | 1.95 | 166 |
| 6238（官方训练集） | 0.099 | 1.73 | 170 |
| 7797（全部样本） | 0.079 | 1.64 | 173 |

样本越少，头部特征值虚高越严重，累计曲线越早触达 95%；样本增多后特征值谱估计趋准，长尾恢复，故 95% 所需维数单调上升。

---

## 8. 分类器的概率与几何基础

### 8.1 贝叶斯决策到最小距离分类器

在高斯等协方差假设 $`p(x \mid \omega_i) = \mathcal{N}(\mu_i, \Sigma)`$ 下，对数后验判别函数展开并消去与类别 $`i`$ 无关的二次项 $`-\frac{1}{2}x^{\mathsf T}\Sigma^{-1}x`$ 后退化为线性判别函数：

$$g_i(x) = x^{\mathsf T}\Sigma^{-1}\mu_i - \frac{1}{2}\mu_i^{\mathsf T}\Sigma^{-1}\mu_i + \ln P(\omega_i).$$

进一步假设 $`\Sigma = \sigma^2 I`$ 且先验相等时，$`g_i(x)`$ 单调等价于 $`-\lVert x - \mu_i \rVert^2`$，即最小距离分类器。

### 8.2 $`k`$-NN 的渐近误差界与偏差-方差权衡

Cover & Hart (1967) 证明，在样本量 $`n \to \infty`$ 时，1-NN 渐近错误率 $`R_{\text{1NN}}`$ 与贝叶斯最优错误率 $`R^*`$ 满足 $`R^* \le R_{\text{1NN}} \le 2R^*`$。注意有限样本上不可用该渐近界反推 $`R^*`$。在 ISOLET 原特征上，5-NN（91.28%）优于 1-NN（88.58%），表明单样本局部噪声较强，增大 $`k`$ 有效降低了方差。

---

## 9. 支持向量机与 RBF 核尺度耦合

### 9.1 软间隔原问题与对偶形式

$$\min_{w, b, \xi} \frac{1}{2}\lVert w \rVert^2 + C\sum_{i=1}^{n}\xi_i \quad \text{s.t.}\quad y_i(w^{\mathsf T}x_i + b) \ge 1 - \xi_i, \enspace  \xi_i \ge 0.$$

对偶问题为

$$\max_{\alpha} \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j K(x_i, x_j) \quad \text{s.t.}\quad 0 \le \alpha_i \le C, \enspace  \sum_{i=1}^{n}\alpha_i y_i = 0.$$

由 KKT 互补松弛条件，仅间隔边界上或违反间隔的样本具有 $`\alpha_i > 0`$（支持向量）。

### 9.2 RBF 核宽度与维数无关参数化

RBF 核 $`K(x, z) = \exp(-\gamma \lVert x - z \rVert^2)`$ 的有效作用半径约为 $`r \approx 1/\sqrt{\gamma}`$。`scikit-learn` 默认 $`\gamma = \frac{1}{p \cdot \mathrm{Var}(X)}`$ 随特征维数 $`p`$ 变化，导致跨表示比较时核宽同步漂移。按训练集中位平方距离归一 $`\gamma = c / \mathrm{median}(\lVert x_i - x_j \rVert^2)`$ 后（`experiments/experiment_gamma.py`）：

| 表示 | 维数 | 默认 `gamma='scale'` 等价 $`c`$ | $`C=1, c=1`$ 测错 | $`C=1, c=2`$ 测错 | $`C=1, c=5`$ 测错 |
|---|---:|---:|---:|---:|---:|
| 原特征 | 617 | 0.913 | 62 | 53 | 53 |
| PCA | 170 | 1.921 | 61 | 52 | 54 |
| LDA | 25 | 0.666 | 80 | 85 | 89 |

相同 $`c`$ 下原特征与 PCA 测错数几乎一致，证实默认参数下 PCA 170 维的“优势”实为超参耦合效应。

---

## 10. 降维的几何视角：PCA、古典 MDS 与 t-SNE

1. **PCA 的最小重构误差等价性**：对列正交矩阵 $`W \in \mathbb{R}^{p \times d}`$，恒有 $`\lVert x_i \rVert^2 = \lVert WW^{\mathsf T}x_i \rVert^2 + \lVert (I - WW^{\mathsf T})x_i \rVert^2`$，故最大化保留方差等价于最小化平方重构误差 $`\sum_i \lVert x_i - WW^{\mathsf T}x_i \rVert^2`$。
2. **古典 MDS 等价于 PCA**：设 $`D^{\odot 2}`$ 为逐元素平方欧氏距离矩阵、$`J = I - \frac{1}{n}\mathbf{1}\mathbf{1}^{\mathsf T}`$。对已中心化数据 $`X_c`$，双中心化矩阵 $`B = -\frac{1}{2} J D^{\odot 2} J = X_c X_c^{\mathsf T}`$ 即 Gram 矩阵，其特征分解 $`Z = U\Lambda^{1/2}`$ 与 PCA 得分 $`X_c V = U\Sigma`$ 在机器精度内完全一致（残差 $`1.53 \times 10^{-15}`$）。
3. **t-SNE**：高维条件概率 $`p_{j|i}`$ 由高斯核及指定困惑度 $`\mathrm{Perp}(P_i) = 2^{H(P_i)}`$ 确定，低维联合概率 $`q_{ij}`$ 采用单自由度重尾 $`t`$ 分布（柯西分布）以缓解低维“拥挤问题”，通过梯度下降最小化 $`KL(P \Vert  Q) = \sum_{i \neq j} p_{ij}\log(p_{ij}/q_{ij})`$。该目标只约束局部邻域而非全局距离，因而二维嵌入下 1-NN 错误率（15.14%，准确率 84.86%）远低于最小距离错误率（33.55%，准确率 66.45%）。

---

## 11. 统计推断与显著性框架

### 11.1 有限样本置信区间

测试正确数 $`K \sim \mathrm{Binomial}(n, p)`$，标准误 $`\mathrm{SE}(\hat{p}) = \sqrt{\hat{p}(1-\hat{p})/n}`$。在 $`n = 1559, \hat{p} \approx 0.96`$ 时，$`\mathrm{SE} \approx 0.50\text{ pp}`$，95% 置信区间 $`\hat{p} \pm 1.96\thinspace \mathrm{SE}`$ 约为 $`\pm 0.97\text{ pp}`$。CV 选参 RBF-SVM（96.79%，50 错）的 95% CI 为 `[95.92%, 97.67%]`，与九成员投票（96.34%，57 错，95% CI `[95.41%, 97.28%]`）大幅重叠。

### 11.2 配对 McNemar 检验

比较同测试集上的两模型 $`A, B`$，统计仅 $`A`$ 错样本数 $`b`$ 与仅 $`B`$ 错样本数 $`c`$，带连续性校正的检验统计量为

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c} \sim \chi^2_1.$$

- 1-NN vs. 教科书 LDA + 1-NN：$`b = 130, c = 51, \chi^2 = 33.61, p = 6.72 \times 10^{-9}`$（极显著）；
- CV 选参 RBF-SVM vs. 九成员投票：$`b = 6, c = 13, \chi^2 = 1.89, p = 0.1687`$（不显著）。

### 11.3 Spearman 秩相关与多重比较控制

- **Spearman 秩相关**：$`\rho_s = 1 - \frac{6\sum d_i^2}{n(n^2 - 1)}`$（无结值情形；存在结值时对平均秩计算 Pearson 相关），对右偏混淆计数稳健。ISOLET 325 个类对上 $`\rho = -0.408, p = 1.83 \times 10^{-14}`$。
- **多重比较**：执行 $`m`$ 次显著性水平为 $`\alpha`$ 的独立检验时，至少出现一次假阳性的概率为 $`1 - (1 - \alpha)^m`$（$`m=8, \alpha=0.05`$ 时达 34%）。因此本项目仅将 $`p < 10^{-4}`$ 的结果认定为强显著结论。

---

## 12. 核心公式速查

| 公式 | 名称 | 作用 |
|---|---|---|
| $`w^{\mathsf T}\Sigma w = \mathrm{Var}(w^{\mathsf T}x)`$ | 投影方差二次型 | PCA / LDA 推导起点 |
| $`\Sigma w = \lambda w`$ | 标准特征值问题 | PCA 主成分方向 |
| $`S_b w = \lambda S_w w`$ | 广义特征值问题 | Fisher LDA 鉴别方向 |
| $`W^{\mathsf T} S_w W = I`$ | 类内白化 | 等价于马氏距离，匹配最小距离分类器 |
| $`S_t = S_w + S_b`$ | 全方差分解 | 区分无监督 PCA 与有监督 LDA |
| $`\mathrm{rank}(S_b) \le c - 1`$ | 鉴别维数上限 | 26 类对应至多 25 维 |
| $`\hat{S}_w = (1-\alpha)S_w + \alpha\frac{\mathrm{tr}(S_w)}{p}I`$ | 收缩协方差估计 | 修正病态条件数（$`1.015 \times 10^5`$） |
| $`X_c = U\Sigma V^{\mathsf T}`$ | 奇异值分解 | 数值稳定且适用于 $`p > n`$ 的 PCA |
| $`(1 + \sqrt{p/n})^2`$ | Marchenko–Pastur 上偏因子 | 解释 PCA 95% 维数随样本量递增（166→170→173） |
| $`K(x, z) = \exp(-\gamma \lVert x - z \rVert^2)`$ | RBF 核 | 需按中位平方距离归一以消除维数耦合 |
| $`B = -\frac{1}{2} J D^{\odot 2} J`$ | 双中心化 Gram 矩阵 | 古典 MDS（等价于 PCA） |
| $`\chi^2 = \frac{(\lvert b - c \rvert - 1)^2}{b + c}`$ | McNemar 统计量 | 同测试集配对模型显著性检验 |
| $`\rho_s = \mathrm{corr}(\mathrm{rank}(d), \mathrm{rank}(n))`$ | Spearman 秩相关 | 质心距离与混淆次数的稳健相关性检验 |

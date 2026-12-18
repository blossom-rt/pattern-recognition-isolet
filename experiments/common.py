# -*- coding: utf-8 -*-
"""Shared experimental utilities: data loading, splits, representations,
classifiers, plotting style, and result serialization.
公共实验模块：数据加载、划分、特征表示、分类器、绘图风格与结果存档。

All experiment scripts import their protocol from this module so that every
reported number originates from a single source of truth:
所有实验脚本统一从本模块读取实验口径，确保论文与文档中的所有数字来源一致：

- Dataset / 数据集:
    isolet/isolet1+2+3+4.data (6,238 train) and isolet5.data (1,559 test).
- Split / 划分:
    Official speaker-disjoint split (120 train speakers vs. 30 test speakers).
- Representations / 特征表示:
    Supervised/parametric transforms (PCA, K-L variants, LDA) are fitted on the
    training set only to prevent leakage. Non-parametric embeddings without
    out-of-sample extension (MDS, t-SNE) are fitted transductively on all samples.
- Classifiers / 分类器:
    Default hyperparameters unless explicitly noted (e.g., tuned RBF-SVM selected
    by 5-fold training-set CV in experiment_tuning.py).
"""

import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from scipy import linalg as sla
from scipy.sparse.linalg import eigsh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

RS = 2026
NC = 26
CLASSES = np.arange(1, NC + 1)

# Dimension-invariant RBF kernel width / 维数无关的 RBF 核宽度参数化:
#     gamma = c / median(||x_i - x_j||^2)
# Avoids sklearn's default gamma='scale' = 1/(p * var) drifting with dimension p.
# c = 2 and C = 10 were selected via 5-fold CV on the 6,238 training samples
# (experiment_tuning.py: CV 97.39%, single test evaluation 96.79%);
# MEDIAN_D2_TRAIN is computed exclusively on the training set.
MEDIAN_D2_TRAIN = 222.4389
GAMMA_TUNED = 2.0 / MEDIAN_D2_TRAIN

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "isolet")
OUT_DIR = os.path.join(HERE, "output")
os.makedirs(OUT_DIR, exist_ok=True)

# Semantic color palette / 语义化配色：主对象=蓝，对照/突出=红，背景=灰
PALETTE = {
    "main": "#0F4D92",
    "secondary": "#3775BA",
    "contrast": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral": "#CFCECE",
    "grey": "#7A7A7A",
    "lightgrey": "#E6E6E6",
}


def setup_font(font_size=7.5):
    """Configure CJK-compatible font and publication-grade Matplotlib defaults.
    配置支持中文的字体及论文排版尺寸（按印刷后 7~8 pt 设定）。"""
    for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if any(f.lower() in ff.name.lower() for ff in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f, "DejaVu Sans"]
            break
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "font.size": font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size + 0.5,
        "xtick.labelsize": font_size - 0.5,
        "ytick.labelsize": font_size - 0.5,
        "legend.fontsize": font_size - 0.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.045,
    })


class Logger:
    """Tee stdout messages to an untracked runtime log file under output/.
    同时输出到终端并保存至 output/run_<tag>.log（不纳入 Git 追踪）。"""

    def __init__(self, tag):
        self.lines = []
        self.t0 = time.time()
        self.path = os.path.join(OUT_DIR, f"run_{tag}.log")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.lines.append(str(msg))

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines))
        return self.path


def load_isolet(path):
    """Load an ISOLET comma-separated .data file into (X, y).
    读取逗号分隔的 ISOLET .data 文件，返回特征矩阵 X 与整型标签 y (1..26)。"""
    X, y = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if not line:
                continue
            v = [float(p) for p in line.split(",")]
            X.append(v[:-1])
            y.append(int(round(v[-1])))
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=int)


def load_official():
    """Load official speaker-disjoint split: isolet1-4 (train) & isolet5 (test).
    加载官方说话人不重叠划分：isolet1-4 为训练集，isolet5 为测试集。"""
    Xtr, ytr = load_isolet(os.path.join(DATA_DIR, "isolet1+2+3+4.data"))
    Xte, yte = load_isolet(os.path.join(DATA_DIR, "isolet5.data"))
    return Xtr, ytr, Xte, yte


def load_all():
    """Concatenate official train and test splits (7,797 samples total).
    拼接官方训练与测试集（共 7,797 个样本）。"""
    Xtr, ytr, Xte, yte = load_official()
    return np.vstack([Xtr, Xte]), np.concatenate([ytr, yte])


def half_split(y):
    """Deterministic per-class first-half / second-half split preserving file order.
    按文件原始顺序对每类取前一半训练、后一半测试，返回 (train_idx, test_idx)。"""
    tr, te = [], []
    for c in CLASSES:
        idx = np.where(y == c)[0]
        h = len(idx) // 2
        tr.extend(idx[:h])
        te.extend(idx[h:])
    return np.array(tr), np.array(te)


def min_dist_predict(Xtr, ytr, Xte):
    """Nearest class-centroid (minimum Euclidean distance) classifier.
    最小距离分类器（以训练集类均值为模板）。"""
    M = np.array([Xtr[ytr == c].mean(axis=0) for c in CLASSES])
    d2 = (Xte ** 2).sum(1)[:, None] - 2 * Xte @ M.T + (M ** 2).sum(1)[None, :]
    return CLASSES[np.argmin(d2, axis=1)]


def knn_predict(Xtr, ytr, Xte, k=1):
    """k-Nearest Neighbors classifier / k 近邻分类器。"""
    return KNeighborsClassifier(n_neighbors=k).fit(Xtr, ytr).predict(Xte)


def svm_predict(Xtr, ytr, Xte, kernel="linear", C=1.0, gamma="scale"):
    """Support Vector Machine classifier / 支持向量机分类器。"""
    return SVC(kernel=kernel, C=C, gamma=gamma).fit(Xtr, ytr).predict(Xte)


def classify(kind, Xtr, ytr, Xte):
    """Unified classifier dispatch returning predicted class labels (1..26).
    统一分类器调度入口，返回测试集预测标签。"""
    if kind == "最小距离":
        return min_dist_predict(Xtr, ytr, Xte)
    if kind == "1-NN":
        return knn_predict(Xtr, ytr, Xte, 1)
    if kind == "5-NN":
        return knn_predict(Xtr, ytr, Xte, 5)
    if kind == "线性SVM":
        return svm_predict(Xtr, ytr, Xte, "linear")
    if kind == "RBF-SVM":
        return svm_predict(Xtr, ytr, Xte, "rbf")
    if kind == "RBF-SVM调参":
        return svm_predict(Xtr, ytr, Xte, "rbf", C=10.0, gamma=GAMMA_TUNED)
    if kind == "MLP":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(64,), max_iter=600,
                             random_state=RS).fit(Xtr, ytr).predict(Xte)
    if kind == "随机森林":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, random_state=RS,
                                      n_jobs=-1).fit(Xtr, ytr).predict(Xte)
    raise ValueError(kind)


CLASSIFIERS = ["最小距离", "1-NN", "5-NN", "线性SVM", "RBF-SVM"]


def evaluate(pred, yte):
    """Return (accuracy, error_count) / 返回 (准确率, 测错样本数)。"""
    err = int((np.asarray(pred) != yte).sum())
    return 1.0 - err / len(yte), err


class KLBasis:
    """Training-set scatter statistics and eigendecompositions shared by PCA,
    K-L discriminant variants, and textbook Fisher LDA.
    训练集散布矩阵与特征分解基类，供 PCA、KL 鉴别变体与教科书 LDA 复用。

        S_b = sum_i P_i (mu_i - mu)(mu_i - mu)^T
        S_w = (1/n) sum_i sum_{x in class i} (x - mu_i)(x - mu_i)^T
    """

    def __init__(self, Xtr, ytr):
        self.Xtr, self.ytr = Xtr, ytr
        self.n, self.d = Xtr.shape
        self.P = np.array([(ytr == c).mean() for c in CLASSES])
        self.mu = np.array([Xtr[ytr == c].mean(axis=0) for c in CLASSES])
        self.mu_all = Xtr.mean(axis=0)

        mu_c = self.mu - self.mu_all
        self.S_b = (mu_c * self.P[:, None]).T @ mu_c

        S_w = np.zeros((self.d, self.d))
        for c in CLASSES:
            Xc = Xtr[ytr == c] - self.mu[c - 1]
            S_w += Xc.T @ Xc
        self.S_w = S_w / self.n

        # PCA: K-L transform of total scatter / 总体散布矩阵的 KL 变换
        Xc_all = Xtr - self.mu_all
        w, U = np.linalg.eigh((Xc_all.T @ Xc_all) / self.n)
        o = np.argsort(w)[::-1]
        self.w_pca, self.U_pca = w[o], U[:, o]
        ratio = np.cumsum(self.w_pca) / self.w_pca.sum()
        self.d_pca95 = int(np.searchsorted(ratio, 0.95) + 1)
        self.pca_ratio = ratio

        # Within-class scatter eigenbasis / S_w 特征坐标系（特征值降序）
        w_sw, U_w = np.linalg.eigh(self.S_w)
        o = np.argsort(w_sw)[::-1]
        self.w_sw, self.U_w = w_sw[o], U_w[:, o]

        # K-L mean discriminant selection / 均值鉴别选择: J_j = u_j^T S_b u_j / lambda_j
        self.J_mean = np.diag(self.U_w.T @ self.S_b @ self.U_w) / self.w_sw
        self.order_mean = np.argsort(self.J_mean)[::-1]

        # K-L mean discriminant compression / 均值鉴别压缩: whiten S_w, then K-L on S_b'
        lam_max = self.w_sw[0]
        keep = self.w_sw > lam_max * 1e-10
        self.B_full = self.U_w[:, keep] / np.sqrt(self.w_sw[keep])
        w_c, V_c = np.linalg.eigh(self.B_full.T @ self.S_b @ self.B_full)
        o = np.argsort(w_c)[::-1]
        self.w_compress = w_c[o]
        self.W_compress = self.B_full @ V_c[:, o][:, :NC - 1]

        # K-L variance discriminant selection / 方差鉴别选择（按熵升序）
        Y = Xtr @ self.U_w
        r = np.zeros((NC, self.d))
        for c in CLASSES:
            r[c - 1] = self.P[c - 1] * Y[ytr == c].var(axis=0, ddof=0) / self.w_sw
        r = np.clip(r, 0, None)
        r /= r.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.entropy = -np.where(r > 0, r * np.log(r), 0.0).sum(axis=0)
        self.order_var = np.argsort(self.entropy)

        # Textbook Fisher LDA: generalized eigenproblem S_b w = lambda S_w w.
        # scipy.linalg.eigh returns eigenvectors normalized to w^T S_w w = 1
        # (within-class whitening). Do NOT re-normalize columns to unit L2 norm,
        # which would break whitening and distort Euclidean distances.
        w_l, W_l = sla.eigh(self.S_b, self.S_w)
        o = np.argsort(w_l)[::-1]
        self.w_lda = w_l[o]
        self.W_lda = W_l[:, o][:, :NC - 1]


def rep_pca(b, Xtr, Xte, d=None):
    """Project onto top-d PCA components (default: 95% cumulative variance)."""
    d = b.d_pca95 if d is None else d
    return (Xtr - b.mu_all) @ b.U_pca[:, :d], (Xte - b.mu_all) @ b.U_pca[:, :d], d


def rep_kl_mean_select(b, Xtr, Xte, d=25):
    """K-L mean discriminant feature selection (top-d S_w eigenvectors)."""
    W = b.U_w[:, b.order_mean[:d]]
    return Xtr @ W, Xte @ W, d


def rep_kl_mean_compress(b, Xtr, Xte):
    """K-L mean discriminant compression (whitened S_b eigenprojection, c-1 dim)."""
    W = b.W_compress
    return Xtr @ W, Xte @ W, W.shape[1]


def rep_kl_var_select(b, Xtr, Xte, d=25):
    """K-L variance discriminant feature selection (lowest-entropy directions)."""
    W = b.U_w[:, b.order_var[:d]]
    return Xtr @ W, Xte @ W, d


def rep_lda(b, Xtr, Xte):
    """Textbook Fisher LDA projection (c-1 = 25 dimensions, S_w-whitened)."""
    W = b.W_lda
    return Xtr @ W, Xte @ W, W.shape[1]


def rep_lda_sklearn(Xtr, ytr, Xte):
    """Shrinkage-regularized LDA via scikit-learn (Ledoit-Wolf shrinkage='auto').
    基于收缩协方差估计的正则化 LDA。"""
    m = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xtr, ytr)
    return m.transform(Xtr), m.transform(Xte), m.transform(Xte).shape[1]


def rep_mds_all(X_all, d=2):
    """Classical Multidimensional Scaling (equivalent to PCA on Euclidean distances).
    古典多维尺度变换（欧氏距离下等价于 PCA），返回全部样本的 d 维坐标。"""
    D2 = pairwise_distances(X_all, metric="euclidean", squared=True)
    rm = D2.mean(axis=1, keepdims=True)
    gm = D2.mean()
    B = D2 - rm - rm.T + gm
    B *= -0.5
    val, vec = eigsh(B, k=d, which="LA")
    o = np.argsort(val)[::-1]
    val, vec = val[o], vec[:, o]
    return vec * np.sqrt(np.clip(val, 0, None)), val


def rep_tsne_all(X_all, d=2, perplexity=30):
    """t-SNE 2D embedding with PCA initialization / 基于 PCA 初始化的二维 t-SNE 嵌入。"""
    Z = TSNE(n_components=d, perplexity=perplexity, init="pca",
             random_state=RS).fit_transform(X_all)
    return Z


def draw_table(fname, col_w, row_h, cells, figsize, dpi=300, font_size=8.5):
    """Render a grid specification to a raster table image."""
    setup_font(font_size)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    yy = 1.0
    for i, h in enumerate(row_h):
        x = 0.0
        for j, cw in enumerate(col_w):
            spec = cells[i][j]
            ax.add_patch(Rectangle((x, yy - h), cw, h, facecolor=spec.get("fill", "white"),
                                   edgecolor="white", linewidth=1.2, zorder=1))
            if spec.get("text"):
                ax.text(x + cw / 2, yy - h / 2, spec["text"], ha="center", va="center",
                        zorder=4, fontsize=spec.get("fs", font_size),
                        color=spec.get("tc", "black"),
                        fontweight="bold" if spec.get("bold") else "normal")
            x += cw
        yy -= h
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"[table] saved {fname}", flush=True)


def save_md(tag, lines):
    """Save a Markdown summary to output/summary_<tag>.md."""
    p = os.path.join(OUT_DIR, f"summary_{tag}.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[md] saved {p}", flush=True)
    return p


def save_json(tag, obj):
    """Save structured JSON results to output/results_<tag>.json."""
    p = os.path.join(OUT_DIR, f"results_{tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    print(f"[json] saved {p}", flush=True)
    return p

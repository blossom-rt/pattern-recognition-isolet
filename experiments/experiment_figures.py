# -*- coding: utf-8 -*-
"""Generate publication and supplementary figures from archived matrix results.
生成论文主图与补充可视化图：
- output/dims-vs-accuracy.png : PCA vs. LDA dimension sweep for 1-NN and Linear SVM (Paper Fig. 1)
- output/pca2d-centroids.png  : 26 class centroids in the 2D PCA plane colored by vowel group

Reads output/results_matrix.json and raw ISOLET data directly (finishes in seconds).
直接读取 output/results_matrix.json 与原始数据，无需重跑矩阵实验。
"""

import json
import os

import numpy as np

import common as C

C.setup_font(7.5)

OUT = C.OUT_DIR
P = C.PALETTE

GROUPS = [
    ("eɪ", "AHJK"),
    ("iː", "BCDEGPTVZ"),
    ("ɛ", "FLMNSX"),
    ("aɪ", "IY"),
    ("oʊ", "O"),
    ("juː", "QU"),
    ("ɑːr", "R"),
    ("w", "W"),
]
LETTERS = [chr(64 + i) for i in range(1, 27)]


def fig_dims():
    """Plot PCA vs. LDA dimension-accuracy curves with 617D raw baselines.
    绘制 PCA 与 LDA 子空间的维数-准确率双面板曲线，并标出 617 维原特征基线。"""
    with open(os.path.join(OUT, "results_matrix.json"), encoding="utf-8") as f:
        d = json.load(f)
    pca_ds, lda_ds = d["pca_ds"], d["lda_ds"]
    raw = d["raw"]

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.52))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.80, bottom=0.225, wspace=0.34)

    for ax, kind, tag in zip(axes, ["1-NN", "线性SVM"], ["(a) 1-NN", "(b) 线性 SVM"]):
        base = raw[kind] * 100
        ax.axhline(base, color="#8a8a8a", ls=(0, (4, 2)), lw=0.8, zorder=1)

        ax.plot(lda_ds, [a * 100 for a in d["sweep"]["lda"][kind]], marker="s",
                ms=2.4, lw=1.0, color=P["contrast"], label="LDA（有监督）", zorder=3)
        ax.plot(pca_ds, [a * 100 for a in d["sweep"]["pca"][kind]], marker="o",
                ms=2.2, lw=1.0, color=P["main"], label="PCA（无监督）", zorder=2)

        ax.set_xlim(0, 180)
        ax.set_ylim(20, 102)
        ax.set_xlabel("特征维数", fontsize=7.0, labelpad=1.4)
        ax.set_title(tag, fontsize=7.4, pad=2.6)
        ax.tick_params(labelsize=6.4, length=2.2, pad=1.4)
        ax.grid(True, lw=0.3, alpha=0.45)
        ax.text(177, base - 7.0, f"617 维基线 {base:.2f}%", fontsize=5.8,
                ha="right", va="top", color="#5a5a5a")

    axes[0].set_ylabel("测试准确率（%）", fontsize=7.0, labelpad=1.6)
    axes[1].set_yticklabels([])

    # Annotate where supervised LDA surpasses the 617D 1-NN baseline (d = 15)
    ax0 = axes[0]
    ax0.annotate("15 维即越过基线", xy=(15, d["sweep"]["lda"]["1-NN"][lda_ds.index(15)] * 100),
                 xytext=(52, 60), fontsize=5.8, color=P["contrast"],
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=P["contrast"],
                                 shrinkA=0, shrinkB=2))

    ax0.legend(loc="lower right", frameon=False, fontsize=6.2, handlelength=1.4,
               handletextpad=0.3, labelspacing=0.25, borderaxespad=0.2)

    fp = os.path.join(OUT, "dims-vs-accuracy.png")
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    print("[fig] saved", fp)


def fig_pca_centroids():
    """Plot 26 class centroids projected onto the top-2 principal components.
    绘制 26 个字母类中心在二维主成分平面上的分布（按元音组着色）。"""
    import matplotlib.pyplot as plt

    X, y = C.load_all()
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = S ** 2
    ratio = ev / ev.sum()
    Z = Xc @ Vt[:2].T
    M = np.array([Z[y == c].mean(axis=0) for c in C.CLASSES])
    within = np.mean([np.linalg.norm(Z[y == c] - M[c - 1], axis=1).mean()
                      for c in C.CLASSES])
    dm = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=2)
    off = dm[~np.eye(26, dtype=bool)]

    colors = plt.get_cmap("tab10")
    gid = {}
    for k, (_, s) in enumerate(GROUPS):
        for ch in s:
            gid[LETTERS.index(ch) + 1] = k

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    fig.subplots_adjust(left=0.115, right=0.99, top=0.985, bottom=0.20)
    ax.scatter(Z[:, 0], Z[:, 1], s=1.2, c="#d9d9d9", alpha=0.55,
               linewidths=0, zorder=1)

    for k, (lab, s) in enumerate(GROUPS):
        idx = [c for c in C.CLASSES if gid[c] == k]
        ax.scatter(M[[c - 1 for c in idx], 0], M[[c - 1 for c in idx], 1],
                   s=16, color=colors(k), edgecolors="white", linewidths=0.4,
                   zorder=3, label=lab)
        for c in idx:
            ax.annotate(LETTERS[c - 1], M[c - 1], fontsize=4.6,
                        fontfamily="Times New Roman", color="#333333",
                        xytext=(2.2, 2.0), textcoords="offset points", zorder=4)

    ax.set_xlabel(f"第一主成分（{ratio[0] * 100:.1f}%）", fontsize=5.4, labelpad=2)
    ax.set_ylabel(f"第二主成分（{ratio[1] * 100:.1f}%）", fontsize=5.4, labelpad=2)
    ax.tick_params(labelsize=5.0, length=2, pad=1.5)
    ax.text(0.02, 0.97, f"类中心平均间距 {off.mean():.2f}，最近的两类 {off.min():.2f}",
            transform=ax.transAxes, fontsize=4.6, va="top", color="#444444")

    leg = fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=4.8,
                     bbox_to_anchor=(0.5, -0.005), handletextpad=0.3,
                     columnspacing=0.8, markerscale=0.8)
    for t in leg.get_texts():
        t.set_fontfamily("Times New Roman")

    fp = os.path.join(OUT, "pca2d-centroids.png")
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    print("[fig] saved", fp,
          f"| within-class spread {within:.2f}, mean centroid dist {off.mean():.2f}, ratio {off.mean() / within:.2f}")


if __name__ == "__main__":
    fig_dims()
    fig_pca_centroids()

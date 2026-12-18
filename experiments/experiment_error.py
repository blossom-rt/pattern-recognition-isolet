# -*- coding: utf-8 -*-
"""Error structure analysis by phonetic vowel group and LDA centroid geometry.
错误结构分析：按英语字母名元音分组统计混淆分布，并检验 LDA 质心距离与混淆次数的相关性。

Outputs / 产出:
- output/error-structure.png : Dual-panel figure (vowel-group confusion matrix + centroid distance scatter, Paper Fig. 2)
- output/summary_error.md, output/results_error.json, output/run_error.log
"""

import os

import numpy as np
from scipy.stats import spearmanr

import common as C

LOG = C.Logger("error")
C.setup_font(7.5)

# Phonetic vowel-group partition of English letter names (defined a priori)
# 英语字母名按主元音先验分组（同组字母仅靠首/尾辅音区分）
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
gid = {}
for k, (_, s) in enumerate(GROUPS):
    for ch in s:
        gid[LETTERS.index(ch) + 1] = k
GROUP_OF = np.array([gid[c] for c in range(1, 27)])

Xtr, ytr, Xte, yte = C.load_official()
B = C.KLBasis(Xtr, ytr)
Ztr, Zte = Xtr @ B.W_lda, Xte @ B.W_lda
LOG(f"[LDA] Train {Xtr.shape[0]} -> {Ztr.shape[1]}D; cond(S_w) = {np.linalg.cond(B.S_w):.3e}")

# Pairwise class-centroid Euclidean distances in the training-fitted LDA subspace
M = np.array([Ztr[ytr == c].mean(axis=0) for c in C.CLASSES])
DIST = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=2)


def confusion(pred):
    cm = np.zeros((27, 27), dtype=int)
    for t, p in zip(yte, pred):
        cm[t, p] += 1
    return cm


def pair_counts(cm):
    """Symmetrized pairwise confusion count: cm[i, j] + cm[j, i]."""
    out = np.zeros((27, 27), dtype=int)
    for i in range(1, 27):
        for j in range(1, 27):
            if i != j:
                out[i, j] = cm[i, j] + cm[j, i]
    return out


def group_report(name, pred, cm, pairs):
    err_all = int((np.asarray(pred) != yte).sum())
    within = between = 0
    for i in range(1, 27):
        for j in range(1, 27):
            if i != j and cm[i, j]:
                if GROUP_OF[i - 1] == GROUP_OF[j - 1]:
                    within += cm[i, j]
                else:
                    between += cm[i, j]
    LOG(f"  {name:<10} total {err_all:>3}, within-vowel {within:>3} ({within / max(err_all, 1):.1%}), "
        f"cross-group {between:>3}")
    return {"total": err_all, "within": within, "between": between,
            "within_ratio": within / max(err_all, 1)}


# Cross-check across three distinct classifier families / 跨三类分类器交叉验证
results = {}
cms = {}
LOG("\nWithin-vowel vs. cross-group error breakdown / 各分类器错误分组统计")
for kind in ["最小距离", "1-NN", "RBF-SVM"]:
    pred = C.classify(kind, Ztr, ytr, Zte) if kind != "最小距离" else C.min_dist_predict(Ztr, ytr, Zte)
    cm = confusion(pred)
    pr = pair_counts(cm)
    cms[kind] = cm
    results[kind] = {"stats": group_report(kind, pred, cm, pr), "pairs": pr, "pred": pred}

MAIN = "最小距离"
cm = cms[MAIN]
pairs = results[MAIN]["pairs"]

# Aggregate across all C(26, 2) = 325 unordered letter pairs
iu = np.triu_indices(26, 1)
i1, i2 = iu[0] + 1, iu[1] + 1
d_pair = DIST[i1 - 1, i2 - 1]
n_pair = pairs[i1, i2]
same = GROUP_OF[i1 - 1] == GROUP_OF[i2 - 1]

rho, pval = spearmanr(d_pair, n_pair)
LOG(f"\n[corr] Centroid distance vs. confusion: Spearman rho = {rho:.3f}, p = {pval:.2e} ({len(d_pair)} pairs)")
LOG(f"[groups] Within-vowel {int(same.sum())} pairs, cross-group {int((~same).sum())} pairs")
LOG(f"[dist] Mean within {d_pair[same].mean():.2f}, cross {d_pair[~same].mean():.2f}, "
    f"ratio {d_pair[same].mean() / d_pair[~same].mean():.2f}")
LOG(f"[conf] Mean per pair within {n_pair[same].mean():.3f}, cross {n_pair[~same].mean():.3f}, "
    f"ratio {n_pair[same].mean() / max(n_pair[~same].mean(), 1e-9):.1f}x")

order = np.argsort(-n_pair)
LOG("\nTop-8 most confusable letter pairs / 最易混的 8 组字母对")
top_pairs = []
for k in order[:8]:
    a, b = LETTERS[i1[k] - 1], LETTERS[i2[k] - 1]
    top_pairs.append((f"{a}–{b}", float(d_pair[k]), int(n_pair[k]),
                      bool(same[k])))
    LOG(f"  {a}–{b}  dist {d_pair[k]:>6.2f}  conf {n_pair[k]:>3}  "
        f"{'within-vowel' if same[k] else 'cross-group'}")

# Reorder confusion matrix by vowel group for panel (a)
seq = [c for k in range(len(GROUPS)) for c in C.CLASSES if GROUP_OF[c - 1] == k]
CMo = cm[np.ix_(seq, seq)].astype(float)
np.fill_diagonal(CMo, 0.0)
bounds = np.cumsum([0] + [sum(GROUP_OF[c - 1] == k for c in C.CLASSES)
                          for k in range(len(GROUPS))])

xs = np.linspace(d_pair.min(), d_pair.max(), 50)
k1, b1 = np.polyfit(d_pair, n_pair, 1)

# Dual-panel publication figure / 双面板论文主图
fig = C.plt.figure(figsize=(3.45, 1.62))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05])

axa = fig.add_subplot(gs[0, 0])
n_g = len(GROUPS)
AGG = np.zeros((n_g, n_g), dtype=int)
for gi in range(n_g):
    ri = slice(bounds[gi], bounds[gi + 1])
    for gj in range(n_g):
        cj = slice(bounds[gj], bounds[gj + 1])
        sub = CMo[ri, cj].copy()
        if gi == gj:
            np.fill_diagonal(sub, 0)
        AGG[gi, gj] = int(sub.sum())
vmax = max(2, int(AGG.max()))
im = axa.imshow(AGG, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
for gi in range(n_g):
    for gj in range(n_g):
        v = AGG[gi, gj]
        if v > 0:
            axa.text(gj, gi, str(v), ha="center", va="center", fontsize=5.2,
                     color="white" if v > vmax * 0.6 else "#333333")
axa.set_xticks(range(n_g))
axa.set_yticks(range(n_g))
axa.set_xticklabels([g for g, _ in GROUPS], fontsize=5.2)
axa.set_yticklabels([g for g, _ in GROUPS], fontsize=5.2)
for t in list(axa.get_xticklabels()) + list(axa.get_yticklabels()):
    t.set_fontfamily("Times New Roman")
axa.tick_params(length=0, pad=1.0)
axa.set_xlabel("判为", fontsize=5.4, labelpad=1.0)
axa.set_title("(a) 元音组混淆矩阵（行=真实，列=判为）", fontsize=5.4, pad=7.0)

axb = fig.add_subplot(gs[0, 1])
axb.scatter(d_pair[~same], n_pair[~same], s=3.5, c=C.PALETTE["neutral"],
            edgecolors="none", zorder=2)
axb.scatter(d_pair[same], n_pair[same], s=5, c=C.PALETTE["contrast"],
            edgecolors="none", zorder=3)
axb.plot(xs, np.maximum(k1 * xs + b1, 0), color=C.PALETTE["main"], lw=0.7, ls="--",
         zorder=4)
axb.set_xlabel("两类质心在 LDA 子空间中的距离", fontsize=5.4, labelpad=1.0)
axb.set_ylabel("混淆次数", fontsize=5.4, labelpad=1.0)
axb.set_ylim(-0.6, n_pair.max() + 1.4)
axb.tick_params(labelsize=5.0, length=1.8, pad=1.2)
axb.grid(alpha=0.20, lw=0.3)
axb.text(0.97, 0.95, f"ρ = {rho:.2f}", transform=axb.transAxes, ha="right",
         va="top", fontsize=5.0, color=C.PALETTE["main"])
for (lbl, dd, nn, ss) in top_pairs[:3]:
    axb.annotate(lbl, (dd, nn), textcoords="offset points", xytext=(3.0, 1.2),
                 fontsize=4.8, color=C.PALETTE["contrast"] if ss else C.PALETTE["grey"])
axb.set_title("(b) 质心距离与混淆次数", fontsize=5.6, pad=7.0)

fig.subplots_adjust(left=0.105, right=0.995, top=0.78, bottom=0.205, wspace=0.34)
fp1 = os.path.join(C.OUT_DIR, "error-structure.png")
fig.savefig(fp1)
C.plt.close(fig)
LOG(f"[fig] saved {fp1}")

# Save bilingual technical summary / 保存双语技术摘要
md = [
    "# Error Structure Analysis / 错误结构分析（ISOLET 官方划分，N_test = 1559）",
    "",
    f"- Primary geometric analysis uses `{MAIN}` (nearest class centroid in the 25D whitened LDA subspace).",
    f"- Vowel groups / 元音分组: {'; '.join(f'/{g}/ {s}' for g, s in GROUPS)}.",
    "",
    "## Within-Vowel vs. Cross-Group Errors / 分组错误统计",
    "",
    "| Classifier / 分类器 | Total Errors | Within-Vowel | Cross-Group | Within-Vowel Share |",
    "|---|---|---|---|---|",
]
for kind, v in results.items():
    s = v["stats"]
    md.append(f"| {kind} | {s['total']} | {s['within']} | {s['between']} | {s['within_ratio']:.1%} |")
md += [
    "",
    "## Pairwise Geometry (325 Unordered Class Pairs) / 类对级统计",
    "",
    f"- Within-vowel pairs: {int(same.sum())}; cross-group pairs: {int((~same).sum())}.",
    f"- Mean LDA centroid distance: within-vowel {d_pair[same].mean():.2f}, cross-group {d_pair[~same].mean():.2f}, "
    f"ratio **{d_pair[same].mean() / d_pair[~same].mean():.2f}**.",
    f"- Mean confusion per pair: within-vowel {n_pair[same].mean():.3f}, cross-group {n_pair[~same].mean():.3f}, "
    f"ratio **{n_pair[same].mean() / max(n_pair[~same].mean(), 1e-9):.1f}×**.",
    f"- Spearman rank correlation: $\\rho =$ **{rho:.3f}**, $p =$ {pval:.2e}.",
    "",
    "## Top-8 Most Confusable Pairs / 最易混类对",
    "",
    "| Pair / 类对 | LDA Centroid Dist | Confusions | Same Vowel Group |",
    "|---|---|---|---|",
]
for lab2, d, n, s in top_pairs:
    md.append(f"| {lab2} | {d:.2f} | {n} | {'Yes' if s else 'No'} |")
md.append("")
md.append(f"> Figure / 配图: `{os.path.basename(fp1)}` ((a) vowel-group confusion matrix, (b) centroid distance vs. confusion).")
C.save_md("error", md)

C.save_json("error", {
    "groups": {g: s for g, s in GROUPS},
    "group_stats": {k: v["stats"] for k, v in results.items()},
    "spearman": {"rho": float(rho), "p": float(pval), "n_pairs": len(d_pair)},
    "dist_mean": {"within": float(d_pair[same].mean()), "between": float(d_pair[~same].mean())},
    "conf_mean": {"within": float(n_pair[same].mean()), "between": float(n_pair[~same].mean())},
    "top_pairs": top_pairs,
    "pairs": [[LETTERS[i1[k] - 1], LETTERS[i2[k] - 1], float(d_pair[k]), int(n_pair[k])]
              for k in range(len(d_pair))],
    "cond_Sw": float(np.linalg.cond(B.S_w)),
})
LOG.save()

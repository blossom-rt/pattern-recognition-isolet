# -*- coding: utf-8 -*-
"""Statistical significance testing: 95% confidence intervals and paired McNemar tests.
统计显著性检验：单模型 95% 置信区间与模型间配对 McNemar 检验。

With N_test = 1,559, a single sample equals 0.064 percentage points. Continuity-
corrected McNemar tests separate genuine accuracy differences from finite-sample noise.

Outputs / 产出:
- output/summary_significance.md, output/results_significance.json, output/run_significance.log
"""

import numpy as np
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

import common as C

LOG = C.Logger("significance")

Xtr, ytr, Xte, yte = C.load_official()
n = len(yte)
B = C.KLBasis(Xtr, ytr)


def ci95(err):
    """Normal-approximation 95% confidence interval for test accuracy."""
    p = 1.0 - err / n
    se = np.sqrt(p * (1 - p) / n)
    return p - 1.96 * se, p + 1.96 * se


def mcnemar(pa, pb):
    """Return (a_wrong_b_right, a_right_b_wrong, chi2_stat, p_value) with continuity correction."""
    ea, eb = pa != yte, pb != yte
    b = int((ea & ~eb).sum())
    c = int((~ea & eb).sum())
    if b + c == 0:
        return b, c, 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, stat, float(1 - chi2.cdf(stat, 1))


P = {}
P["线性SVM"] = C.svm_predict(Xtr, ytr, Xte, "linear")
P["RBF-SVM"] = C.svm_predict(Xtr, ytr, Xte, "rbf")
P["RBF-SVM调参"] = C.svm_predict(Xtr, ytr, Xte, "rbf", C=10.0, gamma=C.GAMMA_TUNED)
P["MLP"] = MLPClassifier(hidden_layer_sizes=(64,), max_iter=600, random_state=C.RS).fit(Xtr, ytr).predict(Xte)
P["随机森林"] = RandomForestClassifier(n_estimators=100, random_state=C.RS, n_jobs=-1).fit(Xtr, ytr).predict(Xte)
P["5-NN"] = C.knn_predict(Xtr, ytr, Xte, k=5)
P["1-NN"] = C.knn_predict(Xtr, ytr, Xte, k=1)
P["最小距离"] = C.min_dist_predict(Xtr, ytr, Xte)

Zs_tr, Zs_te, _ = C.rep_lda_sklearn(Xtr, ytr, Xte)
P["LDA最近中心"] = C.min_dist_predict(Zs_tr, ytr, Zs_te)
P["SVM@LDA"] = C.svm_predict(Zs_tr, ytr, Zs_te, "linear")
P["RBF@LDA"] = C.svm_predict(Zs_tr, ytr, Zs_te, "rbf")
P["LDA+1NN"] = C.knn_predict(Zs_tr, ytr, Zs_te, 1)

Zt_tr, Zt_te, dt = C.rep_lda(B, Xtr, Xte)
P["教科书LDA+1NN"] = C.knn_predict(Zt_tr, ytr, Zt_te, 1)
P["教科书LDA+最小距离"] = C.min_dist_predict(Zt_tr, ytr, Zt_te)
Zp_tr, Zp_te, dp = C.rep_pca(B, Xtr, Xte)
P["PCA+RBF"] = C.svm_predict(Zp_tr, ytr, Zp_te, "rbf")

members = ["线性SVM", "RBF-SVM", "RBF-SVM调参", "MLP", "随机森林", "5-NN",
           "LDA最近中心", "SVM@LDA", "RBF@LDA"]
V = np.array([P[m] for m in members])
vote = []
for j in range(n):
    vals, cnt = np.unique(V[:, j], return_counts=True)
    top = vals[cnt == cnt.max()]
    vote.append(top.min())
P["九成员投票"] = np.array(vote)

LOG(f"N_test = {n}, 1 sample = {100 / n:.3f} pp")
LOG("\nModel accuracies and 95% CIs / 各方案准确率与 95% 置信区间")
acc_rows = []
for k, v in sorted(P.items(), key=lambda kv: (kv[1] != yte).sum()):
    err = int((v != yte).sum())
    lo, hi = ci95(err)
    acc_rows.append((k, err, 100 * (1 - err / n), 100 * lo, 100 * hi))
    LOG(f"  {k:<16} err {err:>4}  acc {100 * (1 - err / n):.2f}%  95%CI [{100 * lo:.2f}, {100 * hi:.2f}]")

pairs = [
    ("RBF-SVM调参", "九成员投票"),
    ("线性SVM", "九成员投票"),
    ("线性SVM", "RBF-SVM调参"),
    ("线性SVM", "PCA+RBF"),
    ("线性SVM", "RBF@LDA"),
    ("1-NN", "教科书LDA+1NN"),
    ("最小距离", "教科书LDA+最小距离"),
    ("教科书LDA+1NN", "LDA+1NN"),
]
LOG("\nPaired McNemar tests (continuity-corrected) / 配对 McNemar 检验")
rows = []
for a, b in pairs:
    bb, cc, stat, p = mcnemar(P[a], P[b])
    sig = "显著" if p < 0.05 else "不显著"
    rows.append((a, b, bb, cc, stat, p, sig))
    LOG(f"  {a} vs {b}: only-A-wrong={bb}, only-B-wrong={cc}, chi2={stat:.2f}, p={p:.4f} -> {sig}")

md = [
    "# Statistical Significance Tests / 显著性检验",
    "",
    f"- Test set size: $N = {n}$ (1 sample = {100 / n:.3f} percentage points).",
    "- Confidence intervals use normal approximation; pairwise comparisons use continuity-corrected McNemar's test.",
    "",
    "## Accuracy & 95% Confidence Intervals / 准确率与 95% 置信区间",
    "",
    "| Model / 方案 | Errors | Accuracy | 95% CI (%) |",
    "|---|---|---|---|",
]
for k, err, acc, lo, hi in acc_rows:
    md.append(f"| {k} | {err} | {acc:.2f}% | [{lo:.2f}, {hi:.2f}] |")
md += [
    "",
    "## Paired McNemar Tests / 配对 McNemar 检验",
    "",
    "| Comparison / 比较 | Only A Wrong ($b$) | Only B Wrong ($c$) | $\\chi^2$ | $p$ | Significant ($\\alpha=0.05$) |",
    "|---|---|---|---|---|---|",
]
for a, b, bb, cc, stat, p, sig in rows:
    md.append(f"| {a} vs {b} | {bb} | {cc} | {stat:.2f} | {p:.4f} | {'Yes / 显著' if sig == '显著' else 'No / 不显著'} |")
md += [
    "",
    "> **Decision criterion**: $|b - c| > 1.96\\sqrt{b + c}$ (before continuity correction). "
    "Differences under ~20 discordant samples do not reach statistical significance on $N = 1559$.",
]
C.save_md("significance", md)
C.save_json("significance", {"n": n, "acc": acc_rows,
                             "mcnemar": [list(r[:6]) + [r[6]] for r in rows]})
LOG.save()

# -*- coding: utf-8 -*-
"""Classifier comparison, 9-member hard-voting ensemble, and error correlation.
多分类器比较、九成员硬投票集成与错误相关性分析。

Evaluates 6 classifiers on raw 617D features plus 3 shrinkage-LDA frontend
pipelines, measures pairwise error Jaccard similarity, and computes the
oracle voting upper bound.

Outputs / 产出:
- output/summary_fusion.md, output/results_fusion.json, output/run_fusion.log
"""

import time

import numpy as np

import common as C

LOG = C.Logger("fusion")
C.setup_font(7.5)

Xtr, ytr, Xte, yte = C.load_official()
NTE = len(yte)
LOG(f"[data] Train {Xtr.shape}, test {Xte.shape} (official speaker-disjoint split)")

Ztr, Zte, dz = C.rep_lda_sklearn(Xtr, ytr, Xte)
LOG(f"[LDA frontend] {Xtr.shape[1]}D -> {dz}D (fitted on training set only)")

# (member_name, representation, common.classify kind; None = LDA nearest centroid)
MEMBERS = [
    ("线性SVM", "617", "线性SVM"),
    ("RBF-SVM", "617", "RBF-SVM"),
    ("RBF-SVM调参", "617", "RBF-SVM调参"),
    ("MLP", "617", "MLP"),
    ("随机森林", "617", "随机森林"),
    ("5-NN", "617", "5-NN"),
    ("LDA最近中心", "LDA", None),
    ("SVM@LDA", "LDA", "线性SVM"),
    ("RBF@LDA", "LDA", "RBF-SVM"),
]

LOG("\nIndividual member accuracy / 单成员测试表现")
preds, accs = {}, {}
for name, rep, kind in MEMBERS:
    t = time.time()
    Atr, Ate = (Xtr, Xte) if rep == "617" else (Ztr, Zte)
    pred = C.min_dist_predict(Atr, ytr, Ate) if kind is None else C.classify(kind, Atr, ytr, Ate)
    acc, err = C.evaluate(pred, yte)
    accs[name], preds[name] = acc, pred
    LOG(f"  {name:<12} rep {rep:<4} acc {acc:.2%}  err {err:>4}  ({time.time() - t:.1f}s)")


def hard_vote(names):
    """Equal-weight majority voting (ties broken by smallest class index)."""
    V = np.zeros((NTE, C.NC))
    for nm in names:
        np.add.at(V, (np.arange(NTE), preds[nm] - 1), 1)
    return np.argmax(V, axis=1) + 1


def evaluate(names, label):
    p = hard_vote(names)
    acc, err = C.evaluate(p, yte)
    LOG(f"  {label:<22} ({len(names)} members)  acc {acc:.2%}  err {err:>4}")
    return acc


LOG("\nHard-voting ensembles / 硬投票集成")
best_single = max(accs, key=accs.get)
LOG(f"  Best single member / 最强单成员: {best_single}  {accs[best_single]:.2%}")

GROUPS = {
    "三强模型（同特征）": ["线性SVM", "RBF-SVM", "MLP"],
    "四强模型（含调参）": ["RBF-SVM调参", "线性SVM", "RBF-SVM", "MLP"],
    "异质五模型（含LDA前端）": ["RBF-SVM", "随机森林", "5-NN", "SVM@LDA", "LDA最近中心"],
    "去掉最弱者（八成员）": [m[0] for m in MEMBERS if m[0] != "5-NN"],
    "全部九成员": [m[0] for m in MEMBERS],
}
vote = {label: evaluate(names, label) for label, names in GROUPS.items()}

LOG("\nPairwise error correlation / 错误相关性分析")
err_sets = {nm: set(np.where(preds[nm] != yte)[0]) for nm in preds}
pairs = [("线性SVM", "RBF-SVM"), ("线性SVM", "MLP"), ("RBF-SVM", "MLP"),
         ("线性SVM", "随机森林"), ("线性SVM", "5-NN")]
overlap = {}
for a, b in pairs:
    ea, eb = err_sets[a], err_sets[b]
    both, union = len(ea & eb), len(ea | eb)
    jac = both / union if union else 0.0
    overlap[f"{a}|{b}"] = dict(共同错=both, 并集=union, Jaccard=round(jac, 3),
                               不一致率=round(len(ea ^ eb) / NTE, 4))
    LOG(f"  {a:<8} vs {b:<10} both {both:>3} / union {union:>3}  "
        f"Jaccard {jac:.3f}  disagreement {len(ea ^ eb) / NTE:.2%}")

LOG("\nSummary / 关键结论")
best_vote = max(vote, key=vote.get)
LOG(f"  Best single: {best_single} {accs[best_single]:.2%}; best vote: {best_vote} "
    f"{vote[best_vote]:.2%} ({100 * (vote[best_vote] - accs[best_single]):+.2f} pp)")
inter_all = set.intersection(*err_sets.values())
LOG(f"  All 9 members wrong simultaneously: {len(inter_all)} -> oracle upper bound "
    f"{(1 - len(inter_all) / NTE):.2%}")
for label, names in GROUPS.items():
    inter = set.intersection(*[err_sets[n] for n in names])
    LOG(f"  {label:<22} all-wrong {len(inter):>3} -> upper bound {(1 - len(inter) / NTE):.2%}")

md = [
    "# Ensemble Voting & Error Correlation / 投票融合与错误相关性",
    "",
    f"- Official speaker-disjoint split / 官方划分: train {Xtr.shape[0]} (`isolet1+2+3+4.data`), test {Xte.shape[0]} (`isolet5.data`).",
    "- Default hyperparameters on raw 617D features (except CV-tuned RBF-SVM); shrinkage-LDA frontend fitted on training set only.",
    "",
    "## Individual Members / 单成员表现",
    "",
    "| Member / 成员 | Rep / 表示 | Accuracy / 准确率 | Errors / 测错 |",
    "|---|---|---|---|",
]
for nm, rep, _ in MEMBERS:
    acc, err = C.evaluate(preds[nm], yte)
    md.append(f"| {nm} | {rep} | {acc:.2%} | {err} |")
md += [
    "",
    "## Hard-Voting Ensembles / 硬投票集成",
    "",
    "| Ensemble / 组合 | Members | Accuracy / 准确率 | Errors / 测错 |",
    "|---|---|---|---|",
]
for label, names in GROUPS.items():
    acc, err = C.evaluate(hard_vote(names), yte)
    md.append(f"| {label} | {len(names)} | {acc:.2%} | {err} |")
md += [
    "",
    "## Pairwise Error Correlation / 错误相关性",
    "",
    "| Pair / 成员对 | Shared Errors | Union | Jaccard | Disagreement Rate |",
    "|---|---|---|---|---|",
]
for k, v in overlap.items():
    a, b = k.split("|")
    md.append(f"| {a} vs {b} | {v['共同错']} | {v['并集']} | {v['Jaccard']} | {v['不一致率']:.2%} |")
md += [
    "",
    f"> Best single member: `{best_single}` ({accs[best_single]:.2%}); best vote: `{best_vote}` "
    f"({vote[best_vote]:.2%}). All 9 members fail simultaneously on {len(inter_all)} test samples "
    f"(oracle upper bound {(1 - len(inter_all) / NTE):.2%}).",
]
C.save_md("fusion", md)
C.save_json("fusion", {
    "单成员": {k: round(v, 4) for k, v in accs.items()},
    "投票": {k: round(v, 4) for k, v in vote.items()},
    "错误相关性": overlap,
    "同时错": {k: len(v) for k, v in
               [(label, set.intersection(*[err_sets[n] for n in names]))
                for label, names in GROUPS.items()]},
    "n_test": NTE,
    "d_lda": dz,
})
LOG(f"\n[done] Elapsed {time.time() - LOG.t0:.1f}s")
LOG.save()

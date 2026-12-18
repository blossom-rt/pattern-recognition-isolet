# -*- coding: utf-8 -*-
"""Cross-script consistency verification and independent anchor recomputation.
跨脚本一致性核查与独立锚点复算。

Verifies two invariants / 核查两项不变量:
1. Cross-script agreement: quantities reported by multiple scripts must match
   identically across results_matrix/fusion/speaker/error.json.
2. Independent recomputation: key anchor metrics are recomputed from raw data
   via common.py and matched against archived JSON values.

Exits with non-zero status on any mismatch.
Outputs / 产出: output/summary_paper_numbers.md, output/run_verify.log
"""

import json
import os

import common as C

LOG = C.Logger("verify")
C.setup_font(7.5)


def load(tag):
    with open(os.path.join(C.OUT_DIR, f"results_{tag}.json"), encoding="utf-8") as f:
        return json.load(f)


M, F, S, E = load("matrix"), load("fusion"), load("speaker"), load("error")
NTE = M["n_test"]
assert NTE == 1559, NTE

fails = []


def check(name, values, expect=None, tol=0):
    vals = [v for v in values if v is not None]
    ok = True
    if expect is not None:
        ok = ok and all(abs(v - expect) <= tol for v in vals)
    ok = ok and (len(set(vals)) <= 1)
    tag = "PASS" if ok else "FAIL"
    if not ok:
        fails.append(name)
    LOG(f"  [{tag}] {name:<42} {vals}" + (f" (expect {expect})" if expect is not None else ""))


def err_of_acc(acc, n=NTE):
    return int(round((1.0 - acc) * n))


LOG("1. Cross-script consistency checks / 跨脚本交叉核对")
raw = M["table"]["原特征"]["scores"]
check("Raw 617D Linear SVM errors", [raw["线性SVM"]["err"], err_of_acc(F["单成员"]["线性SVM"]),
                                     S["结果"]["官方划分"]["线性SVM"]["err"]], 62)
check("Raw 617D 1-NN errors", [raw["1-NN"]["err"], S["结果"]["官方划分"]["1-NN"]["err"]], 178)
check("Raw 617D RBF-SVM errors", [raw["RBF-SVM"]["err"], err_of_acc(F["单成员"]["RBF-SVM"])], 62)
check("Test set size", [NTE, S["结果"]["官方划分"]["线性SVM"]["n"]], 1559)
check("Speakers in isolet1-4", [S["说话人数"]["isolet1-4"]], 120)
check("Speakers in isolet5", [S["说话人数"]["isolet5"]], 30)
check("Complete 2-rep pairs (isolet1-4)", [S["样本对"]], 3118)

LOG("\n2. Independent recomputation from raw data / 独立复算锚点")
Xtr, ytr, Xte, yte = C.load_official()
check("Training set size", [Xtr.shape[0]], 6238)
check("Test set size (loaded)", [Xte.shape[0]], 1559)
check("Feature dimensionality", [Xtr.shape[1]], 617)
LOG(f"  [info] Train {Xtr.shape}, Test {Xte.shape}, Classes {yte.min()}..{yte.max()}")

pred_md = C.min_dist_predict(Xtr, ytr, Xte)
pred_nn = C.classify("1-NN", Xtr, ytr, Xte)
check("Recompute Raw Min-Dist errors", [C.evaluate(pred_md, yte)[1], raw["最小距离"]["err"]], 196)
check("Recompute Raw 1-NN errors", [C.evaluate(pred_nn, yte)[1], raw["1-NN"]["err"]], 178)

B = C.KLBasis(Xtr, ytr)
Ztr, Zte, dz = C.rep_lda(B, Xtr, Xte)
lda_md = C.evaluate(C.min_dist_predict(Ztr, ytr, Zte), yte)[1]
lda_nn = C.evaluate(C.classify("1-NN", Ztr, ytr, Zte), yte)[1]
check("Recompute Textbook LDA Min-Dist errors", [lda_md, M["table"]["LDA"]["scores"]["最小距离"]["err"]], 91)
check("Recompute Textbook LDA 1-NN errors", [lda_nn, M["table"]["LDA"]["scores"]["1-NN"]["err"]], 99)
check("LDA subspace dim = c - 1", [dz], 25)
check("K-L mean compression == LDA (all classifiers)",
      [M["table"]["KL均值鉴别压缩"]["scores"][k]["err"] - M["table"]["LDA"]["scores"][k]["err"]
       for k in C.CLASSIFIERS], 0)

LOG("\n3. 50/50 split numerical regression anchors / 50/50 划分回归基准自检")
for k, v in M["check"].items():
    LOG(f"  [{'PASS' if v['pass'] else 'FAIL'}] 50/50 anchor: {k:<16} dim {v['dim']:>3}  "
        f"Min-Dist {v['min_dist']:>4} / 1-NN {v['nn1']:>4} (expect {v['expect']})")
    if not v["pass"]:
        fails.append(f"check:{k}")

LOG("\n4. Consolidated paper metrics / 论文核心数字总表")
key = [
    ("Raw 617D · Linear SVM / 原特征·线性SVM", f"{raw['线性SVM']['acc']:.2%} ({raw['线性SVM']['err']} err)"),
    ("Raw 617D · 1-NN / 原特征·1-NN", f"{raw['1-NN']['acc']:.2%} ({raw['1-NN']['err']} err)"),
    ("LDA 25D · Min-Dist / LDA·最小距离", f"{M['table']['LDA']['scores']['最小距离']['acc']:.2%} ({lda_md} err)"),
    ("PCA 170D · RBF-SVM (Table 2 best)",
     f"{M['table']['PCA']['scores']['RBF-SVM']['acc']:.2%} ({M['table']['PCA']['scores']['RBF-SVM']['err']} err)"),
    ("CV-tuned RBF-SVM (C=10, c=2)", f"{F['单成员']['RBF-SVM调参']:.2%}"),
    ("9-member hard voting / 九成员投票", f"{F['投票']['全部九成员']:.2%}"),
    ("Voting oracle upper bound / 投票理论上限", f"{1 - F['同时错']['全部九成员'] / NTE:.2%}"),
    ("Unseen-speaker drop: Linear SVM", f"{100 * (S['结果']['同训陌生人']['线性SVM']['acc'] - S['结果']['说话人内']['线性SVM']['acc']):+.2f} pp"),
    ("Unseen-speaker drop: 1-NN", f"{100 * (S['结果']['同训陌生人']['1-NN']['acc'] - S['结果']['说话人内']['1-NN']['acc']):+.2f} pp"),
    ("Random-split inflation: Linear SVM", f"{100 * (S['结果']['随机划分']['线性SVM']['acc'] - S['结果']['官方划分']['线性SVM']['acc']):+.2f} pp"),
    ("Within-vowel error share (LDA Min-Dist)", f"{E['group_stats']['最小距离']['within_ratio']:.1%}"),
    ("Centroid dist ratio (within / cross)",
     f"{E['dist_mean']['within']:.2f} / {E['dist_mean']['between']:.2f} = "
     f"{E['dist_mean']['within'] / E['dist_mean']['between']:.2f}"),
    ("Mean confusion ratio (within / cross)", f"{E['conf_mean']['within'] / E['conf_mean']['between']:.1f}x"),
    ("Centroid dist vs. confusion (Spearman)", f"rho = {E['spearman']['rho']:.3f}, p = {E['spearman']['p']:.2e}"),
]
for k, v in key:
    LOG(f"  {k:<44} {v}")

md = [
    "# Consolidated Paper Metrics / 论文数字总表（统一口径自动生成）",
    "",
    f"- Official speaker-disjoint split: train {Xtr.shape[0]} / test {Xte.shape[0]}; table entries report test error counts.",
    "- Parametric transforms (PCA / K-L / LDA) are fitted on the training set only; MDS and t-SNE are fitted transductively on all samples.",
    "",
    "## Representation × Classifier Matrix (Table 2) / 表示 × 分类器矩阵",
    "",
    "| Representation / 表示 | Dim | " + " | ".join(C.CLASSIFIERS) + " |",
    "|---|---|" + "---|" * len(C.CLASSIFIERS),
]
for rep, v in M["table"].items():
    md.append(f"| {rep} | {v['dim']} | " +
              " | ".join(str(v["scores"][k]["err"]) for k in C.CLASSIFIERS) + " |")
md += [
    "",
    "## Key Metrics / 其他核心指标",
    "",
    "| Metric / 指标 | Value / 数值 |",
    "|---|---|",
]
for k, v in key:
    md.append(f"| {k} | {v} |")
md += ["", f"> Verification status: {len(fails)} failed." if fails else "> Verification status: ALL CHECKS PASSED / 一致性核查全部通过。"]
C.save_md("paper_numbers", md)

LOG("")
if fails:
    LOG(f"[FAIL] {len(fails)} mismatches: {fails}")
else:
    LOG("[PASS] All consistency checks passed.")
LOG.save()
raise SystemExit(1 if fails else 0)

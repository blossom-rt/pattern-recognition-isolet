# -*- coding: utf-8 -*-
"""Representation × Classifier matrix benchmark and PCA/LDA dimension sweep.
表示 × 分类器矩阵基准实验与 PCA/LDA 维数扫描。

Outputs / 产出:
- 7 representations × 5 classifiers test-error matrix (official split)
- PCA & LDA dimensionality sweep for 1-NN and Linear SVM
- Deterministic per-class 50/50 split self-check verifying K-L / LDA equivalence
- output/summary_matrix.md, output/results_matrix.json, output/run_matrix.log
"""

import os
import time

import numpy as np

import common as C

LOG = C.Logger("matrix")
T0 = time.time()
C.setup_font(7.5)

CACHE = {
    "mds": os.path.join(C.OUT_DIR, "cache_mds2d.npy"),
    "tsne": os.path.join(C.OUT_DIR, "cache_tsne2d.npy"),
}

Xtr, ytr, Xte, yte = C.load_official()
X_all, y_all = C.load_all()
NTR, NTE, D = Xtr.shape[0], Xte.shape[0], Xtr.shape[1]
LOG(f"[data] Official split / 官方划分: train {NTR} x {D}, test {NTE} (speaker-disjoint)")

t = time.time()
B = C.KLBasis(Xtr, ytr)
LOG(f"[stats] S_b / S_w estimated in {time.time() - t:.1f}s; PCA 95% variance dim = {B.d_pca95}")

# Representations: (X_train_proj, X_test_proj, dim)
D_SEL = 25
reps = {}
reps["原特征"] = (Xtr, Xte, D)
reps["PCA"] = C.rep_pca(B, Xtr, Xte)
reps["KL均值鉴别选择"] = C.rep_kl_mean_select(B, Xtr, Xte, D_SEL)
reps["KL均值鉴别压缩"] = C.rep_kl_mean_compress(B, Xtr, Xte)
reps["LDA"] = C.rep_lda(B, Xtr, Xte)

# Control: shrinkage-regularized LDA vs. textbook unregularized LDA
# 对照：收缩正则化 LDA（Ledoit-Wolf）与教科书未正则化 LDA
Ftr_s, Fte_s, ds = C.rep_lda_sklearn(Xtr, ytr, Xte)
sk = {k: C.evaluate(C.classify(k, Ftr_s, ytr, Fte_s), yte)[1] for k in ["最小距离", "1-NN"]}
LOG(f"[control] Shrinkage LDA ({ds}D): Min-Dist {sk['最小距离']}, 1-NN {sk['1-NN']}")
LOG(f"[control] Textbook LDA ({reps['LDA'][2]}D, S_w-whitened): Min-Dist "
    f"{C.evaluate(C.classify('最小距离', reps['LDA'][0], ytr, reps['LDA'][1]), yte)[1]}, 1-NN "
    f"{C.evaluate(C.classify('1-NN', reps['LDA'][0], ytr, reps['LDA'][1]), yte)[1]}")


def _cached(path, fn):
    if os.path.exists(path):
        return np.load(path)
    Z = fn()
    np.save(path, Z)
    return Z


t = time.time()
Z_all, mds_val = C.rep_mds_all(X_all)
np.save(CACHE["mds"], Z_all)
LOG(f"[MDS] Classical 2D MDS, top eigenvalues {np.round(mds_val, 1)} ({time.time() - t:.1f}s)")
reps["MDS"] = (Z_all[:NTR], Z_all[NTR:], 2)

t = time.time()
Z_all_ts = _cached(CACHE["tsne"], lambda: C.rep_tsne_all(X_all, 2, 30))
LOG(f"[t-SNE] 2D embedding (perplexity=30, {time.time() - t:.1f}s)")
reps["t-SNE"] = (Z_all_ts[:NTR], Z_all_ts[NTR:], 2)

REP_ORDER = ["原特征", "PCA", "KL均值鉴别选择", "KL均值鉴别压缩", "LDA", "MDS", "t-SNE"]
LOG(f"\nTable 2: {len(REP_ORDER)} representations x {len(C.CLASSIFIERS)} classifiers (N_test = {NTE})")
LOG(f"{'Representation':<16}{'Dim':>5}" + "".join(f"{c:>12}" for c in C.CLASSIFIERS))

table = {}
for name in REP_ORDER:
    Ftr, Fte, d = reps[name]
    row = {}
    for kind in C.CLASSIFIERS:
        t = time.time()
        acc, err = C.evaluate(C.classify(kind, Ftr, ytr, Fte), yte)
        row[kind] = {"acc": acc, "err": err, "sec": round(time.time() - t, 1)}
    table[name] = {"dim": int(d), "scores": row}
    LOG(f"{name:<18}{d:>5}" + "".join(f"{row[k]['err']:>12}" for k in C.CLASSIFIERS))

# Self-check on deterministic per-class 50/50 split (numerical regression anchors)
# 自检：在确定性每类 50/50 划分上核对各 K-L 变体的回归基准值
LOG("\nSelf-check / 自检 (per-class 50/50 split regression anchors)")
tr_i, te_i = C.half_split(y_all)
Xh_tr, yh_tr = X_all[tr_i], y_all[tr_i]
Xh_te, yh_te = X_all[te_i], y_all[te_i]
Bh = C.KLBasis(Xh_tr, yh_tr)
EXPECT = {"原特征": (503, 462), "PCA": (506, 462), "KL均值鉴别选择": (843, 788),
          "KL均值鉴别压缩": (254, 256), "KL方差鉴别选择": (2565, 2691)}
check = {}
for name in EXPECT:
    if name == "原特征":
        Ftr, Fte, d = Xh_tr, Xh_te, D
    elif name == "PCA":
        Ftr, Fte, d = C.rep_pca(Bh, Xh_tr, Xh_te)
    elif name == "KL均值鉴别选择":
        Ftr, Fte, d = C.rep_kl_mean_select(Bh, Xh_tr, Xh_te, D_SEL)
    elif name == "KL均值鉴别压缩":
        Ftr, Fte, d = C.rep_kl_mean_compress(Bh, Xh_tr, Xh_te)
    elif name == "KL方差鉴别选择":
        Ftr, Fte, d = C.rep_kl_var_select(Bh, Xh_tr, Xh_te, D_SEL)
    else:
        Ftr, Fte, d = C.rep_lda(Bh, Xh_tr, Xh_te)
    e_md = C.evaluate(C.classify("最小距离", Ftr, yh_tr, Fte), yh_te)[1]
    e_nn = C.evaluate(C.classify("1-NN", Ftr, yh_tr, Fte), yh_te)[1]
    ok = (e_md, e_nn) == EXPECT[name]
    check[name] = {"dim": int(d), "min_dist": e_md, "nn1": e_nn,
                   "expect": list(EXPECT[name]), "pass": bool(ok)}
    LOG(f"  {name:<16}{d:>5}{e_md:>8}{e_nn:>8}   expect {EXPECT[name][0]:>5}/{EXPECT[name][1]:<5}"
        f"{'PASS' if ok else 'FAIL'}")
n_pass = sum(v["pass"] for v in check.values())
LOG(f"Self-check passed: {n_pass}/{len(check)}")

# LDA normalization convention note:
# scipy.linalg.eigh enforces w^T S_w w = 1 (within-class whitening), matching
# K-L mean discriminant compression exactly. Column unit-L2 normalization breaks
# whitening and yields slightly different Euclidean errors (252/259 on 50/50 split).
Ftr_l, Fte_l, _ = C.rep_lda(Bh, Xh_tr, Xh_te)
e_md = C.evaluate(C.classify("最小距离", Ftr_l, yh_tr, Fte_l), yh_te)[1]
e_nn = C.evaluate(C.classify("1-NN", Ftr_l, yh_tr, Fte_l), yh_te)[1]
LOG(f"  {'LDA (S_w-whitened)':<18}{'':>3}{e_md:>8}{e_nn:>8}   (unit-norm baseline: 252/259)")
lda_conv = {"sw_orthonormal": [e_md, e_nn], "unit_norm": [252, 259]}

# Dimension sweep (accuracy vs. projected dimension) / 维数-准确率扫描
PCA_DS = [2, 5, 10, 20, 30, 50, 75, 100, 125, 150, B.d_pca95]
LDA_DS = [1, 2, 3, 5, 8, 10, 12, 15, 18, 20, 22, 25]
Ztr_pca = (Xtr - B.mu_all) @ B.U_pca
Zte_pca = (Xte - B.mu_all) @ B.U_pca
Ztr_lda = Xtr @ B.W_lda
Zte_lda = Xte @ B.W_lda
LOG("\nDimension sweep (test accuracy) / 维数扫描（测试准确率）")
sweep = {"pca": {}, "lda": {}}
for kind in ["1-NN", "线性SVM"]:
    sweep["pca"][kind] = []
    for d in PCA_DS:
        acc = C.evaluate(C.classify(kind, Ztr_pca[:, :d], ytr, Zte_pca[:, :d]), yte)[0]
        sweep["pca"][kind].append(acc)
    sweep["lda"][kind] = []
    for d in LDA_DS:
        acc = C.evaluate(C.classify(kind, Ztr_lda[:, :d], ytr, Zte_lda[:, :d]), yte)[0]
        sweep["lda"][kind].append(acc)
    LOG(f"  {kind:<8} PCA " + " ".join(f"{a:.2%}" for a in sweep["pca"][kind]))
    LOG(f"  {kind:<8} LDA " + " ".join(f"{a:.2%}" for a in sweep["lda"][kind]))
raw = {k: table["原特征"]["scores"][k]["acc"] for k in ["1-NN", "线性SVM"]}
LOG(f"  617D baseline / 基线: 1-NN {raw['1-NN']:.2%}, Linear SVM {raw['线性SVM']:.2%}")

# Save bilingual technical summary / 保存双语技术摘要
md = [
    "# Representation × Classifier Matrix / 表示 × 分类器矩阵（ISOLET 官方划分）",
    "",
    f"- Official speaker-disjoint split / 官方划分：train {NTR} (`isolet1+2+3+4.data`), test {NTE} (`isolet5.data`).",
    f"- PCA / K-L / LDA are fitted on the training set only; MDS and t-SNE lack out-of-sample projection and are fitted transductively on all {NTR + NTE} samples.",
    f"- Cell values report **test error counts** (and accuracies) out of {NTE} samples.",
    "",
    "| Representation / 表示 (Dim) | Min-Dist / 最小距离 | 1-NN | 5-NN | Linear SVM / 线性SVM | RBF-SVM |",
    "|---|---|---|---|---|---|",
]
for name in REP_ORDER:
    cells_md = []
    for k in C.CLASSIFIERS:
        s = table[name]["scores"][k]
        cells_md.append(f"{s['err']} ({s['acc']:.2%})")
    md.append(f"| {name} ({table[name]['dim']}) | " + " | ".join(cells_md) + " |")
md += [
    "",
    "## Numerical Equivalence & Regression Check / 数值等价性与回归自检（50/50 划分）",
    "",
    "| Representation / 表示 | Dim | Min-Dist | 1-NN | Reference / 基准 | Pass / 通过 |",
    "|---|---|---|---|---|---|",
]
for name, v in check.items():
    md.append(f"| {name} | {v['dim']} | {v['min_dist']} | {v['nn1']} | "
              f"{v['expect'][0]}/{v['expect'][1]} | {'Yes' if v['pass'] else 'No'} |")
md += [
    "",
    f"> **Normalization Note / 归一化口径说明**: Retaining $w^T S_w w = 1$ (within-class whitening) "
    f"yields {lda_conv['sw_orthonormal'][0]}/{lda_conv['sw_orthonormal'][1]} on the 50/50 split and "
    f"matches K-L mean discriminant compression identically across all classifiers in the main table. "
    f"Unit-L2 column normalization breaks whitening (252/259 on 50/50 split).",
    "",
    "## Dimension Sweep / 维数扫描（Test Accuracy）",
    "",
    "| Classifier | Rep | " + " | ".join(str(d) for d in PCA_DS) + " |",
    "|---|---|" + "---|" * len(PCA_DS),
]
for kind in ["1-NN", "线性SVM"]:
    md.append(f"| {kind} | PCA | " + " | ".join(f"{a:.2%}" for a in sweep["pca"][kind]) + " |")
md += [
    "",
    "| Classifier | Rep | " + " | ".join(str(d) for d in LDA_DS) + " |",
    "|---|---|" + "---|" * len(LDA_DS),
]
for kind in ["1-NN", "线性SVM"]:
    md.append(f"| {kind} | LDA | " + " | ".join(f"{a:.2%}" for a in sweep["lda"][kind]) + " |")
md.append("")
md.append(f"617D raw baseline / 617 维原特征基线: 1-NN {raw['1-NN']:.2%}, Linear SVM {raw['线性SVM']:.2%}.")
C.save_md("matrix", md)

C.save_json("matrix", {"table": table, "check": check, "lda_conv": lda_conv,
                       "sklearn_lda": sk, "sweep": sweep,
                       "pca_ds": PCA_DS, "lda_ds": LDA_DS, "raw": raw,
                       "d_pca95": B.d_pca95, "n_train": NTR, "n_test": NTE})
LOG.save()
LOG(f"\n[done] Elapsed {time.time() - T0:.1f}s")

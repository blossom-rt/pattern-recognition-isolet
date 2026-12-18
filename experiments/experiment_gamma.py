# -*- coding: utf-8 -*-
"""Coupling between RBF kernel width and feature dimensionality.
核宽度与特征维数的耦合对照实验。

In Table 2, PCA 170D + RBF-SVM achieves 53 errors vs. 62 errors on raw 617D.
Because sklearn's default gamma='scale' = 1/(p * var) changes with dimension p,
this control normalizes kernel width by the training-set median squared distance:

    gamma = c / median(||x_i - x_j||^2)

Equal c corresponds to equal neighborhood coverage regardless of dimensionality.

Outputs / 产出:
- output/summary_gamma.md, output/results_gamma.json, output/run_gamma.log
"""

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.svm import SVC

import common as C

LOG = C.Logger("gamma")
C.setup_font(7.5)

Xtr, ytr, Xte, yte = C.load_official()
B = C.KLBasis(Xtr, ytr)

PGC = C.rep_pca(B, Xtr, Xte)       # PCA 95% cumulative variance
ZLD = C.rep_lda(B, Xtr, Xte)       # Textbook Fisher LDA
REPS = [("原特征", Xtr, Xte), ("PCA", PGC[0], PGC[1]), ("LDA", ZLD[0], ZLD[1])]
CS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
CC = [1.0, 10.0]

rs = np.random.RandomState(C.RS)
sub = rs.choice(len(ytr), size=min(1500, len(ytr)), replace=False)

out = {}
for name, Atr, Ate in REPS:
    d2 = pairwise_distances(Atr[sub], Atr[sub], metric="euclidean", squared=True)
    med = float(np.median(d2[np.triu_indices(len(sub), 1)]))
    pooled_var = float(Atr.var())
    g_scale = 1.0 / (Atr.shape[1] * pooled_var)
    LOG(f"\n[{name}] dim={Atr.shape[1]}, train median(d^2)={med:.4f}, "
        f"default gamma='scale'={g_scale:.3e} (equiv c={g_scale * med:.3f})")

    base = C.evaluate(SVC(kernel="rbf").fit(Atr, ytr).predict(Ate), yte)
    LOG(f"  Default (C=1, gamma='scale')  err={base[1]}")

    rows = []
    for Cv in CC:
        for c in CS:
            g = c / med
            err = C.evaluate(SVC(kernel="rbf", C=Cv, gamma=g).fit(Atr, ytr).predict(Ate), yte)[1]
            rows.append((Cv, c, err))
            LOG(f"  C={Cv:<4} c={c:<5} gamma={g:.3e}  err={err}")

    best = min(rows, key=lambda r: r[2])
    LOG(f"  -> best C={best[0]:g}, c={best[1]:g}, err={best[2]}")
    out[name] = dict(dim=int(Atr.shape[1]), med_d2=med, gamma_scale=g_scale,
                     c_of_scale=g_scale * med,
                     default_err=base[1], grid=[list(r) for r in rows],
                     best=list(best))

LOG("\nHorizontal comparison at identical c (C=1) / 同一 c 下的横向比较")
LOG(f"  {'c':>5}  " + "  ".join(f"{n:>8}" for n, _, _ in REPS))
for c in CS:
    line = []
    for name, _, _ in REPS:
        v = [r[2] for r in out[name]["grid"] if abs(r[1] - c) < 1e-9 and r[0] == 1.0]
        line.append(f"{v[0]:>8}" if v else " " * 8)
    LOG(f"  {c:>5}  " + "  ".join(line))

md = [
    "# RBF Kernel Width vs. Dimensionality / 核宽度与特征维数的耦合",
    "",
    "- Official split / 官方划分: train 6,238 / test 1,559; RBF-SVM.",
    "- Dimension-invariant parameterization: `gamma = c / median(||x_i - x_j||^2)` computed on the training set.",
    "",
    "## Best Kernel Width per Representation / 各表示最优核宽",
    "",
    "| Representation / 表示 | Dim | Default `gamma='scale'` Equiv. `c` | Default Errors | Best `(C, c)` | Best Errors |",
    "|---|---|---|---|---|---|",
]
for name, _, _ in REPS:
    v = out[name]
    md.append(f"| {name} | {v['dim']} | {v['c_of_scale']:.3f} | {v['default_err']} | "
              f"(C={v['best'][0]:g}, c={v['best'][1]:g}) | {v['best'][2]} |")
md += [
    "",
    "## Test Errors at Matched `c` (`C = 1`) / 同一 c 下的测试错数",
    "",
    "| `c` | " + " | ".join(n for n, _, _ in REPS) + " |",
    "|---|" + "---|" * len(REPS),
]
for c in CS:
    cells = []
    for name, _, _ in REPS:
        v = [r[2] for r in out[name]["grid"] if abs(r[1] - c) < 1e-9 and r[0] == 1.0]
        cells.append(str(v[0]) if v else "—")
    md.append(f"| {c:g} | " + " | ".join(cells) + " |")
C.save_md("gamma", md)
C.save_json("gamma", out)
LOG.save()

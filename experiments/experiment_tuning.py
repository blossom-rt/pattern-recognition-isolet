# -*- coding: utf-8 -*-
"""Leakage-free hyperparameter selection for RBF-SVM via training-set 5-fold CV.
无泄漏 RBF-SVM 超参选择：严格在训练集内进行 5 折交叉验证，测试集仅评估一次。

Protocol / 口径:
1. Run 5-fold StratifiedKFold CV exclusively on the 6,238 training samples over
   C in {1, 3, 10} and dimension-invariant gamma = c / median(||x_i - x_j||^2),
   c in {0.5, 1.0, 2.0, 5.0}.
2. Evaluate the CV-selected configuration once on isolet5 (1,559 samples).
3. Also report oracle test-set grid best as a control to quantify potential
   optimistic bias from test-set selection.

Outputs / 产出:
- output/summary_tuning.md, output/results_tuning.json, output/run_tuning.log
"""

import time

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

import common as C

RS = 42
GRID_C = [1.0, 3.0, 10.0]
GRID_RATIO = [0.5, 1.0, 2.0, 5.0]
N_FOLD = 5
N_PAIR = 3000


def median_d2(X, rng):
    """Median squared Euclidean distance over N_PAIR random pairs from X."""
    n = X.shape[0]
    i = rng.integers(0, n, N_PAIR)
    j = rng.integers(0, n, N_PAIR)
    diff = X[i] - X[j]
    return float(np.median((diff ** 2).sum(1)))


def main():
    log = C.Logger("tuning")
    log("Leakage-free RBF-SVM hyperparameter selection / 核参数选择口径检验")
    log("")

    Xtr, ytr, Xte, yte = C.load_official()
    log(f"Train {Xtr.shape[0]} x {Xtr.shape[1]}, test {Xte.shape[0]}")
    log(f"Grid: C in {GRID_C}, gamma = c / median(d^2), c in {GRID_RATIO}")
    log(f"{N_FOLD}-fold StratifiedKFold CV on training set only")
    log("")

    rng = np.random.default_rng(RS)
    base_d2 = median_d2(Xtr, rng)
    log(f"Training-set median(||x_i - x_j||^2) = {base_d2:.4f}")
    log("")

    skf = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=RS)
    folds = list(skf.split(Xtr, ytr))

    rows = []
    for Cc in GRID_C:
        for ratio in GRID_RATIO:
            accs = []
            for tr_idx, va_idx in folds:
                Xf, yf = Xtr[tr_idx], ytr[tr_idx]
                Xv, yv = Xtr[va_idx], ytr[va_idx]
                d2 = median_d2(Xf, rng)
                model = SVC(kernel="rbf", C=Cc, gamma=ratio / d2).fit(Xf, yf)
                accs.append(float((model.predict(Xv) == yv).mean()))
            cv_mean = float(np.mean(accs))
            cv_std = float(np.std(accs))
            rows.append({"C": Cc, "c": ratio, "cv": cv_mean, "cv_std": cv_std})
            log(f"C={Cc:<5g} c={ratio:<4g} CV {cv_mean * 100:.2f}% +- {cv_std * 100:.2f}%")

    log("")

    best = max(rows, key=lambda r: (r["cv"], -r["C"], -r["c"]))
    log(f"CV-selected: C={best['C']:g}, c={best['c']:g} (train CV {best['cv'] * 100:.2f}%)")
    log("")

    for r in rows:
        model = SVC(kernel="rbf", C=r["C"], gamma=r["c"] / base_d2).fit(Xtr, ytr)
        pred = model.predict(Xte)
        r["test_err"] = int((pred != yte).sum())
        r["test_acc"] = 1.0 - r["test_err"] / len(yte)

    for r in rows:
        mark = "  <- CV selected" if (r["C"], r["c"]) == (best["C"], best["c"]) else ""
        log(f"C={r['C']:<5g} c={r['c']:<4g} Train-CV {r['cv'] * 100:.2f}%  "
            f"Test {r['test_acc'] * 100:.2f}% ({r['test_err']} err){mark}")

    log("")

    chosen = next(r for r in rows if (r["C"], r["c"]) == (best["C"], best["c"]))
    best_test = min(rows, key=lambda r: r["test_err"])
    log(f"CV-selected test performance: {chosen['test_acc'] * 100:.2f}% ({chosen['test_err']} err)")
    log(f"Oracle test-set grid best   : C={best_test['C']:g}, c={best_test['c']:g}, "
        f"{best_test['test_acc'] * 100:.2f}% ({best_test['test_err']} err)")
    log(f"Oracle optimistic gap       : {chosen['test_err'] - best_test['test_err']} samples "
        f"(+{(best_test['test_acc'] - chosen['test_acc']) * 100:.2f} pp)")
    log("")

    pred_default = C.classify("RBF-SVM", Xtr, ytr, Xte)
    acc_def, err_def = C.evaluate(pred_default, yte)
    log(f"Control: default gamma='scale' RBF-SVM test {acc_def * 100:.2f}% ({err_def} err)")

    model = SVC(kernel="rbf", C=chosen["C"], gamma=chosen["c"] / base_d2).fit(Xtr, ytr)
    pred_chosen = model.predict(Xte)
    acc_c, err_c = C.evaluate(pred_chosen, yte)
    n = len(yte)
    half = 1.96 * np.sqrt(acc_c * (1 - acc_c) / n)
    log(f"CV-selected 95% CI: [{(acc_c - half) * 100:.2f}, {(acc_c + half) * 100:.2f}]")
    log("")

    both = int(((pred_chosen != yte) & (pred_default != yte)).sum())
    only_c = err_c - both
    only_d = err_def - both
    log(f"Error overlap vs. default RBF: both={both}, only-tuned={only_c}, only-default={only_d}")

    for r in rows:
        r["cv"] = round(r["cv"] * 100, 4)
        r["cv_std"] = round(r["cv_std"] * 100, 4)
        r["test_acc"] = round(r["test_acc"] * 100, 4)

    md = [
        "# Leakage-Free Hyperparameter Selection / 核参数选择口径检验",
        "",
        f"- Official split: train {Xtr.shape[0]} / test {Xte.shape[0]}; {N_FOLD}-fold CV inside training set only.",
        f"- Dimension-invariant kernel width: `gamma = c / median(d^2)`, training `median(d^2) = {base_d2:.4f}`.",
        "",
        "## Grid Search Results / 网格搜索结果",
        "",
        "| `C` | `c` | Train 5-Fold CV | Test Accuracy | Test Errors |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(f"| {r['C']:g} | {r['c']:g} | {r['cv']:.2f}% ± {r['cv_std']:.2f}% | "
                  f"{r['test_acc']:.2f}% | {r['test_err']} |")
    md += [
        "",
        "## Conclusions / 结论",
        "",
        f"- Training-set CV selects `C={chosen['C']:g}, c={chosen['c']:g}`, achieving **{acc_c * 100:.2f}%** "
        f"({err_c} errors, 95% CI [{(acc_c - half) * 100:.2f}, {(acc_c + half) * 100:.2f}]) on a single test evaluation.",
        f"- Oracle test-set selection reaches {best_test['test_acc'] * 100:.2f}% ({best_test['test_err']} errors), "
        f"an optimistic bias of only {(best_test['test_acc'] - chosen['test_acc']) * 100:.2f} pp ({chosen['test_err'] - best_test['test_err']} samples).",
        f"- Default `gamma='scale'` RBF-SVM achieves {acc_def * 100:.2f}% ({err_def} errors).",
        "",
    ]
    C.save_md("tuning", md)
    C.save_json("tuning", {
        "grid": rows,
        "chosen": {"C": chosen["C"], "c": chosen["c"], "acc": round(acc_c * 100, 4), "err": err_c},
        "best_on_test": {"C": best_test["C"], "c": best_test["c"],
                         "acc": round(best_test["test_acc"], 4), "err": best_test["test_err"]},
        "default": {"acc": round(acc_def * 100, 4), "err": err_def},
        "median_d2": round(base_d2, 4),
        "overlap": {"both_wrong": both, "only_chosen": only_c, "only_default": only_d},
    })
    log("")
    log(f"[done] Elapsed {time.time() - log.t0:.1f}s")
    log.save()


if __name__ == "__main__":
    main()

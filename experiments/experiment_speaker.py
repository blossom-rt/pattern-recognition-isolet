# -*- coding: utf-8 -*-
"""Speaker generalization and data-split leakage analysis.
说话人泛化能力与随机划分泄漏分析。

ISOLET stores utterances in contiguous speaker blocks (~52 rows per speaker:
26 letters × 2 repetitions). Reconstructing speaker boundaries enables four
controlled split protocols:

- A  (Intra-speaker / 说话人内)    : Train on rep 1, test on rep 2 of the same 120 speakers.
- A' (Cross-speaker / 同训陌生人)  : Same rep-1 training set as A, tested on 30 unseen speakers (isolet5).
- B  (Official split / 官方划分)   : Train on all 120 speakers (isolet1-4), test on 30 unseen speakers (isolet5).
- C  (Random split / 随机划分)     : Speaker-agnostic random 80/20 split (5 seeds).

A -> A' isolates unseen-speaker generalization drop; C - B measures optimistic
inflation caused by ignoring speaker identity.

Outputs / 产出:
- output/summary_speaker.md, output/results_speaker.json, output/run_speaker.log
"""

import numpy as np

import common as C

LOG = C.Logger("speaker")
C.setup_font(7.5)

X14, y14, X5, y5 = C.load_official()
CLFS = ["线性SVM", "1-NN"]


def segment_speakers(y):
    """Segment contiguous speaker blocks (at most 2 repetitions per letter per speaker).
    Handles 51-row blocks caused by missing F/M utterances without relying on letter order."""
    blocks, p, n = [], 0, len(y)
    while p < n:
        cnt = np.zeros(C.NC + 1, dtype=int)
        q = p
        while q < n and cnt[y[q]] < 2:
            cnt[y[q]] += 1
            q += 1
        blocks.append((p, q))
        p = q
    return blocks


def reps_of(blocks, y):
    """Return row indices for repetition 1 and repetition 2 within each speaker block."""
    r1, r2 = [], []
    for p, q in blocks:
        first = {}
        for i in range(p, q):
            c = y[i]
            if c not in first:
                first[c] = i
            else:
                r2.append(i)
        r1.extend(first.values())
    return np.array(sorted(r1)), np.array(sorted(r2))


b14, b5 = segment_speakers(y14), segment_speakers(y5)
LOG(f"[data] isolet1-4: {len(y14)} samples, {len(b14)} speakers")
LOG(f"[data] isolet5  : {len(y5)} samples, {len(b5)} speakers")
sizes = np.array([q - p for p, q in b14])
LOG(f"[check] Utterances per speaker: mode={np.bincount(sizes).argmax()}, range={sizes.min()}..{sizes.max()}")

r1, r2 = reps_of(b14, y14)
LOG(f"[check] Complete 2-repetition pairs in isolet1-4: {len(r2)}")


def score(Ftr, ftr, Fte, fte, kind):
    pred = C.classify(kind, Ftr, ftr, Fte)
    return C.evaluate(pred, fte)


res = {"说话人内": {}, "同训陌生人": {}, "官方划分": {}, "随机划分": {}}

LOG("\nA. Intra-speaker / 说话人内 (rep 1 -> rep 2, same 120 speakers)")
for nm in CLFS:
    a, e = score(X14[r1], y14[r1], X14[r2], y14[r2], nm)
    res["说话人内"][nm] = dict(acc=round(a, 4), err=e, n=len(r2))
    LOG(f"  {nm:<8} train {len(r1)} / test {len(r2)}   acc {a:.2%} (err {e})")

LOG("\nA'. Cross-speaker / 同训陌生人 (same rep-1 train set -> 30 unseen speakers)")
for nm in CLFS:
    a, e = score(X14[r1], y14[r1], X5, y5, nm)
    res["同训陌生人"][nm] = dict(acc=round(a, 4), err=e, n=len(y5))
    LOG(f"  {nm:<8} train {len(r1)} / test {len(y5)}  acc {a:.2%} (err {e})")

LOG("\nB. Official speaker-disjoint split / 官方划分 (120 -> 30 speakers)")
for nm in CLFS:
    a, e = score(X14, y14, X5, y5, nm)
    res["官方划分"][nm] = dict(acc=round(a, 4), err=e, n=len(y5))
    LOG(f"  {nm:<8} train {len(y14)} / test {len(y5)}  acc {a:.2%} (err {e})")

LOG("\nC. Speaker-agnostic random 80/20 split / 随机划分 (5 seeds)")
Xa, ya = C.load_all()
for nm in CLFS:
    accs = []
    for k in range(5):
        rs = np.random.RandomState(C.RS + k)
        idx = rs.permutation(len(ya))
        cut = int(0.8 * len(ya))
        accs.append(score(Xa[idx[:cut]], ya[idx[:cut]], Xa[idx[cut:]], ya[idx[cut:]], nm)[0])
    m, sd = float(np.mean(accs)), float(np.std(accs))
    res["随机划分"][nm] = dict(acc=round(m, 4), std=round(sd, 4), n=int(len(ya) * 0.2))
    LOG(f"  {nm:<8} acc {m:.2%} +- {sd:.2%}")

LOG("\nSummary / 关键结论")
for nm in CLFS:
    a_in = res["说话人内"][nm]["acc"]
    a_st = res["同训陌生人"][nm]["acc"]
    a_of = res["官方划分"][nm]["acc"]
    a_rd = res["随机划分"][nm]["acc"]
    LOG(f"  {nm:<8} intra {a_in:.2%} / cross {a_st:.2%} / official {a_of:.2%} / random {a_rd:.2%}")
    LOG(f"           Unseen-speaker drop (A' - A): {100 * (a_st - a_in):+.2f} pp")
    LOG(f"           Random-split inflation (C - B): {100 * (a_rd - a_of):+.2f} pp")

md = [
    "# Speaker Generalization & Split Protocol / 说话人因素分析",
    "",
    f"- `isolet1+2+3+4.data`: {len(y14)} samples, {len(b14)} speakers; `isolet5.data`: {len(y5)} samples, {len(b5)} speakers.",
    "- Speaker IDs are reconstructed from contiguous 2-repetition blocks.",
    "",
    "| Split Protocol / 划分方式 | Train / Test | Linear SVM / 线性SVM | 1-NN |",
    "|---|---|---|---|",
]
rows = [("Intra-speaker / 说话人内 (rep 1 → rep 2)", "说话人内", f"{len(r1)} / {len(r2)}"),
        ("Cross-speaker / 同训陌生人 (same train → isolet5)", "同训陌生人", f"{len(r1)} / {len(y5)}"),
        ("Official split / 官方划分 (speaker-disjoint)", "官方划分", f"{len(y14)} / {len(y5)}")]
for label, key, nt in rows:
    md.append(f"| {label} | {nt} | {res[key]['线性SVM']['acc']:.2%} | {res[key]['1-NN']['acc']:.2%} |")
md.append(f"| Random 80/20 / 随机划分 (speaker-agnostic, 5 seeds) | 80% / 20% | "
          f"{res['随机划分']['线性SVM']['acc']:.2%} ± {res['随机划分']['线性SVM']['std']:.2%} | "
          f"{res['随机划分']['1-NN']['acc']:.2%} ± {res['随机划分']['1-NN']['std']:.2%} |")
md += [
    "",
    f"> Unseen-speaker generalization drop (fixed training set): Linear SVM "
    f"{100 * (res['同训陌生人']['线性SVM']['acc'] - res['说话人内']['线性SVM']['acc']):+.2f} pp, "
    f"1-NN {100 * (res['同训陌生人']['1-NN']['acc'] - res['说话人内']['1-NN']['acc']):+.2f} pp. "
    f"Optimistic inflation from speaker-agnostic random split vs. official split: Linear SVM "
    f"{100 * (res['随机划分']['线性SVM']['acc'] - res['官方划分']['线性SVM']['acc']):+.2f} pp, "
    f"1-NN {100 * (res['随机划分']['1-NN']['acc'] - res['官方划分']['1-NN']['acc']):+.2f} pp.",
]
C.save_md("speaker", md)
C.save_json("speaker", {"结果": res, "说话人数": {"isolet1-4": len(b14), "isolet5": len(b5)},
                        "样本对": len(r2)})
LOG.save()

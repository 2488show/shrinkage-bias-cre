"""Can recomposing the objective improve ranking of measured specificity?

Framing first, because it rules out the obvious move. Pearson and Spearman
are invariant to monotone linear transforms of the score, so inflating the
predicted MinGap's variance from 0.474 back to the measured 0.679 changes
NOTHING about ranking. Any real gain has to change how the three per-cell
predictions are combined, not how the final number is scaled.

Four candidates, all evaluated out-of-fold against measured MinGap:

  raw        p_target - max(p_off1, p_off2)              the current practice
  percell    calibrate each cell linearly, then compose  helps only if the
                                                         per-cell slopes differ
  softmax    replace hard max over off-targets with a    hard max over two
             temperature-smoothed max                    noisy estimates is
                                                         biased upward
                                                         (winner's curse), which
                                                         biases MinGap downward
  learned    regress measured MinGap on the three        lets the fit weight
             predictions                                 cells and sidestep the
                                                         max nonlinearity
  learned+   same plus max/min/spread features           can express the
                                                         nonlinearity directly

5-fold cross-fitting: every sequence is scored by a model that never saw it,
so the comparison is honest. Bootstrap CIs on each correlation and on the
gain over raw.

Reads preds.tsv, so no rescoring. Ground truth is measured MPRA activity.
"""

import csv

import numpy as np
from scipy.stats import pearsonr, spearmanr

CELLS = ["K562", "HepG2", "SKNSH"]
FOLDS, BOOT, SEED = 5, 2000, 0

rows = list(csv.DictReader(open("preds.tsv"), delimiter="\t"))
m = {c: np.array([float(r["m_" + c]) for r in rows]) for c in CELLS}
p = {c: np.array([float(r["p_" + c]) for r in rows]) for c in CELLS}
n = len(rows)
print(f"{n} held-out sequences, {FOLDS}-fold cross-fitting")


def hard_gap(v, t):
    o = [c for c in CELLS if c != t]
    return v[t] - np.maximum(v[o[0]], v[o[1]])


def soft_max(a, b, tau):
    """Temperature-smoothed max; tau -> 0 recovers the hard max."""
    if tau <= 0:
        return np.maximum(a, b)
    hi = np.maximum(a, b)
    return hi + tau * np.log1p(np.exp(-np.abs(a - b) / tau))


# --- is the max over off-targets biased upward? -----------------------------

print("\n" + "=" * 72)
print("WINNER'S CURSE CHECK  (max of two noisy estimates vs max of truth)")
print("=" * 72)
for t in CELLS:
    o = [c for c in CELLS if c != t]
    pm, mm = np.maximum(p[o[0]], p[o[1]]), np.maximum(m[o[0]], m[o[1]])
    # the per-cell predictions are near-unbiased, so a gap here is selection bias
    bias_single = np.mean([np.mean(p[c] - m[c]) for c in o])
    print(f"{t:<8} off-target max: predicted {pm.mean():+.3f} vs measured "
          f"{mm.mean():+.3f}  (bias {pm.mean() - mm.mean():+.3f}; "
          f"per-cell bias {bias_single:+.3f})")

# --- fold assignment --------------------------------------------------------

rng = np.random.default_rng(SEED)
fold = rng.permutation(n) % FOLDS


def fit_predict(target, method):
    """Return out-of-fold composed scores for one target cell type."""
    off = [c for c in CELLS if c != target]
    truth = hard_gap(m, target)
    out = np.empty(n)

    for k in range(FOLDS):
        tr, te = fold != k, fold == k

        if method == "raw":
            out[te] = hard_gap(p, target)[te]

        elif method == "percell":
            cal = {}
            for c in CELLS:
                A = np.vstack([p[c][tr], np.ones(tr.sum())]).T
                cal[c] = np.linalg.lstsq(A, m[c][tr], rcond=None)[0]
            q = {c: cal[c][0] * p[c] + cal[c][1] for c in CELLS}
            out[te] = hard_gap(q, target)[te]

        elif method == "softmax":
            best, best_tau = -2.0, 0.0
            for tau in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2):
                cand = p[target][tr] - soft_max(p[off[0]][tr], p[off[1]][tr], tau)
                s = spearmanr(cand, truth[tr])[0]
                if s > best:
                    best, best_tau = s, tau
            out[te] = p[target][te] - soft_max(p[off[0]][te], p[off[1]][te], best_tau)

        elif method in ("learned", "learned+"):
            def feats(mask):
                cols = [p[c][mask] for c in CELLS]
                if method == "learned+":
                    hi = np.maximum(p[off[0]][mask], p[off[1]][mask])
                    lo = np.minimum(p[off[0]][mask], p[off[1]][mask])
                    cols += [hi, lo, hi - lo, p[target][mask] - hi]
                cols.append(np.ones(mask.sum()))
                return np.vstack(cols).T

            beta = np.linalg.lstsq(feats(tr), truth[tr], rcond=None)[0]
            out[te] = feats(te) @ beta

    return out, truth


def boot_gain(x_new, x_raw, y, stat):
    r = np.random.default_rng(SEED)
    d = [stat(x_new[i], y[i])[0] - stat(x_raw[i], y[i])[0]
         for i in (r.integers(0, len(y), len(y)) for _ in range(BOOT))]
    return np.percentile(d, [2.5, 97.5])


METHODS = ["raw", "percell", "softmax", "learned", "learned+"]

for stat, label in ((spearmanr, "Spearman"), (pearsonr, "Pearson")):
    print("\n" + "=" * 72)
    print(f"RANKING MEASURED MinGap - {label} (out-of-fold)")
    print("=" * 72)
    print(f"{'method':<11}" + "".join(f"{c:>11}" for c in CELLS) + f"{'mean':>9}{'gain 95% CI':>20}")
    base = {}
    for meth in METHODS:
        vals, cis = [], []
        for t in CELLS:
            s, truth = fit_predict(t, meth)
            vals.append(stat(s, truth)[0])
            if meth == "raw":
                base[t] = s
            else:
                cis.append(boot_gain(s, base[t], truth, stat))
        mean = float(np.mean(vals))
        if meth == "raw":
            ci_txt = "-"
        else:
            lo = float(np.mean([c[0] for c in cis]))
            hi = float(np.mean([c[1] for c in cis]))
            ci_txt = f"[{lo:+.3f}, {hi:+.3f}]"
        print(f"{meth:<11}" + "".join(f"{v:>11.3f}" for v in vals) + f"{mean:>9.3f}{ci_txt:>20}")

print("\nA CI that excludes zero means the recomposition genuinely improves")
print("ranking of measured specificity. A CI spanning zero means it does not,")
print("and the honest result is that the shrinkage is not fixable this way.")

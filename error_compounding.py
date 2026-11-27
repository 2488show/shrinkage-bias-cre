"""Follow-up: how much accuracy is lost when accurate predictions are composed?

The first run showed Malinois predicting each cell type at Pearson r ~0.88 on
Gosai's held-out chromosomes, but predicted MinGap (target minus max
off-target) ranking measured MinGap at only rho ~0.63. If that gap is real it
matters to the whole field, because every method here optimizes a composed
objective while reporting component accuracy.

This script scales up and puts confidence intervals on the gap. It also asks
whether the loss is worse for SK-N-SH, the cell type three independent papers
struggled with.

No sequences are designed. Ground truth is measured MPRA activity.
"""

import csv
import random
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr

from proto_tools import MalinoisScoreConfig, MalinoisScoreInput, run_malinois_score

CELLS = ["K562", "HepG2", "SKNSH"]
SEQ_LEN = 200
N = 10000
BOOT = 2000
SEED = 0

# --- load the full held-out set, subsample ----------------------------------

rows = [r for r in csv.DictReader(open("mpra_holdout_full.tsv"), delimiter="\t")
        if len(r["sequence"]) == SEQ_LEN]
random.Random(SEED).shuffle(rows)
rows = rows[:N]
print(f"scoring {len(rows)} held-out sequences (chr 7/13)")

seqs = [r["sequence"] for r in rows]
meas = {c: np.array([float(r[f"{c}_log2FC"]) for r in rows]) for c in CELLS}

# --- score ------------------------------------------------------------------

t0 = time.perf_counter()
out = run_malinois_score(
    MalinoisScoreInput(sequences=seqs),
    MalinoisScoreConfig(cell_types=CELLS, device="cpu", batch_size=128),
)
print(f"scored in {time.perf_counter() - t0:.0f}s")

pred = {c: [] for c in CELLS}
for res in out.results:
    d = res.scores.model_dump() if hasattr(res.scores, "model_dump") else dict(res.scores)
    for c in CELLS:
        pred[c].append(float(d[c]))
pred = {c: np.array(v) for c, v in pred.items()}


def gap(v, target):
    off = [c for c in CELLS if c != target]
    return v[target] - np.maximum(v[off[0]], v[off[1]])


def boot_ci(x, y, stat, n=BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = [stat(x[i], y[i])[0] for i in
            (rng.integers(0, len(x), len(x)) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])


# --- components vs their composition ----------------------------------------

print("\n" + "=" * 74)
print("COMPONENT ACCURACY vs COMPOSED ACCURACY  (n = %d)" % len(seqs))
print("=" * 74)
print(f"{'quantity':<26} {'Pearson r':>10} {'95% CI':>18} {'Spearman':>10}")

comp_r = {}
for c in CELLS:
    r = pearsonr(pred[c], meas[c])[0]
    lo, hi = boot_ci(pred[c], meas[c], pearsonr)
    s = spearmanr(pred[c], meas[c])[0]
    comp_r[c] = r
    print(f"{c + ' activity':<26} {r:>10.3f} {f'[{lo:.3f}, {hi:.3f}]':>18} {s:>10.3f}")

print("-" * 74)
gap_r = {}
for c in CELLS:
    pg, mg = gap(pred, c), gap(meas, c)
    r = pearsonr(pg, mg)[0]
    lo, hi = boot_ci(pg, mg, pearsonr)
    s = spearmanr(pg, mg)[0]
    gap_r[c] = r
    print(f"{c + ' MinGap':<26} {r:>10.3f} {f'[{lo:.3f}, {hi:.3f}]':>18} {s:>10.3f}")

print("\n" + "=" * 74)
print("ACCURACY LOST BY COMPOSING")
print("=" * 74)
print(f"{'target':<10} {'components':>12} {'composed':>10} {'drop':>8} {'relative':>10}")
for c in CELLS:
    off = [x for x in CELLS if x != c]
    base = np.mean([comp_r[c]] + [comp_r[o] for o in off])
    drop = base - gap_r[c]
    print(f"{c:<10} {base:>12.3f} {gap_r[c]:>10.3f} {drop:>8.3f} {-100 * drop / base:>9.1f}%")

print(f"\nmean component r : {np.mean(list(comp_r.values())):.3f}")
print(f"mean composed r  : {np.mean(list(gap_r.values())):.3f}")

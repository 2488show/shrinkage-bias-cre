"""Is the 21% accuracy drop a model pathology or just arithmetic?

Taking a difference of two noisy predictions can lower correlation for a dull
reason: the difference has a smaller spread than its components, so the same
absolute error eats a larger share of the signal. That would make the drop
real but uninteresting as a claim about models.

Three checks distinguish the two stories:

  A. Spread. Compare the SD of measured MinGap with the SD of measured
     single-cell activity. If MinGap's spread is much smaller, arithmetic
     explains part of the drop.
  B. Error correlation across cell types. Malinois predicts all three from
     one network, so its errors may be correlated. Correlated errors CANCEL
     in a difference, which should help, not hurt.
  C. Predicted drop under an error model, versus observed. If the observed
     composed r matches what A and B predict, the drop is accounted for and
     the honest claim is about practice, not pathology.

Writes predictions to preds.tsv so later analysis needs no rescoring.
"""

import csv
import os
import random

import numpy as np
from scipy.stats import pearsonr

from proto_tools import MalinoisScoreConfig, MalinoisScoreInput, run_malinois_score

CELLS = ["K562", "HepG2", "SKNSH"]
N, SEED, CACHE = 10000, 0, "preds.tsv"

# --- get predictions (cached) -----------------------------------------------

if os.path.exists(CACHE):
    rows = list(csv.DictReader(open(CACHE), delimiter="\t"))
    print(f"reusing {CACHE}: {len(rows)} rows")
else:
    src = [r for r in csv.DictReader(open("mpra_holdout_full.tsv"), delimiter="\t")
           if len(r["sequence"]) == 200]
    random.Random(SEED).shuffle(src)
    src = src[:N]
    out = run_malinois_score(
        MalinoisScoreInput(sequences=[r["sequence"] for r in src]),
        MalinoisScoreConfig(cell_types=CELLS, device="cpu", batch_size=128),
    )
    rows = []
    for r, res in zip(src, out.results, strict=True):
        d = res.scores.model_dump() if hasattr(res.scores, "model_dump") else dict(res.scores)
        rows.append({**{f"m_{c}": r[f"{c}_log2FC"] for c in CELLS},
                     **{f"p_{c}": d[c] for c in CELLS}})
    with open(CACHE, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {CACHE}: {len(rows)} rows")

m = {c: np.array([float(r[f"m_{c}"]) for r in rows]) for c in CELLS}
p = {c: np.array([float(r[f"p_{c}"]) for r in rows]) for c in CELLS}
err = {c: p[c] - m[c] for c in CELLS}


def gap(v, t):
    o = [c for c in CELLS if c != t]
    return v[t] - np.maximum(v[o[0]], v[o[1]])


# --- A. spread ---------------------------------------------------------------

print("\n" + "=" * 70)
print("A. SPREAD OF THE SIGNAL (measured)")
print("=" * 70)
print(f"{'quantity':<22} {'SD':>8}")
for c in CELLS:
    print(f"{c + ' activity':<22} {m[c].std():>8.3f}")
for c in CELLS:
    print(f"{c + ' MinGap':<22} {gap(m, c).std():>8.3f}")
mean_act_sd = np.mean([m[c].std() for c in CELLS])
mean_gap_sd = np.mean([gap(m, c).std() for c in CELLS])
print(f"\nmean activity SD {mean_act_sd:.3f} vs mean MinGap SD {mean_gap_sd:.3f} "
      f"-> MinGap spread is {100 * mean_gap_sd / mean_act_sd:.0f}% of activity spread")

# --- B. error structure ------------------------------------------------------

print("\n" + "=" * 70)
print("B. PREDICTION ERROR")
print("=" * 70)
print(f"{'cell':<10} {'error SD':>10}")
for c in CELLS:
    print(f"{c:<10} {err[c].std():>10.3f}")
print("\nerror correlation between cell types:")
for i, a in enumerate(CELLS):
    for b in CELLS[i + 1:]:
        print(f"  {a} vs {b}: {pearsonr(err[a], err[b])[0]:+.3f}")
print("\nerror SD of the composed quantity:")
for c in CELLS:
    print(f"  {c} MinGap: {(gap(p, c) - gap(m, c)).std():>6.3f}")

# --- C. accounted for? -------------------------------------------------------

print("\n" + "=" * 70)
print("C. OBSERVED vs WHAT SPREAD AND ERROR PREDICT")
print("=" * 70)
print(f"{'target':<10} {'observed r':>11} {'predicted r':>12} {'residual':>10}")
for c in CELLS:
    sig = gap(m, c).std()
    noise = (gap(p, c) - gap(m, c)).std()
    # correlation implied by a signal-plus-independent-noise model
    implied = sig / np.sqrt(sig ** 2 + noise ** 2)
    obs = pearsonr(gap(p, c), gap(m, c))[0]
    print(f"{c:<10} {obs:>11.3f} {implied:>12.3f} {obs - implied:>+10.3f}")

print("\nIf predicted and observed agree, the drop is fully explained by the")
print("smaller spread of MinGap plus the error it inherits - arithmetic, not")
print("a hidden model defect. The practical warning still stands: the number")
print("people report is component accuracy, the number they optimize is not.")

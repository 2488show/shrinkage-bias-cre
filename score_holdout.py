"""Minimal feasibility test: does a composed objective rank measured CREs
better than a single-cell-type objective?

Two things happen here.

1. PIPELINE CHECK. Score Gosai's held-out chromosome 7/13 sequences with
   Malinois through proto-tools and correlate against measured log2FC. Gosai
   et al report r around 0.88 on exactly this holdout, so recovering that
   number validates the whole path. Anything far off means a bug, not a
   finding.

2. THE ACTUAL QUESTION. For each target cell type, compare two ways of
   ranking sequences by measured specificity (MinGap = target log2FC minus
   the larger off-target log2FC):
     - single:   rank by predicted target activity alone
     - composed: rank by predicted MinGap (target minus max off-target)
   If composing the three predictions ranks measured specificity better than
   the single prediction does, that is the effect the thesis would be about.

Nothing is designed here. Every sequence was measured in the lab already, so
the ground truth is real data, not an oracle model.
"""

import csv
import time

from scipy.stats import pearsonr, spearmanr

from proto_tools import MalinoisScoreConfig, MalinoisScoreInput, run_malinois_score

CELLS = ["K562", "HepG2", "SKNSH"]
SEQ_LEN = 200

# --- load -------------------------------------------------------------------

rows = list(csv.DictReader(open("mpra_holdout.tsv"), delimiter="\t"))
kept = [r for r in rows if len(r["sequence"]) == SEQ_LEN]
print(f"loaded {len(rows)} rows; {len(kept)} are exactly {SEQ_LEN} bp "
      f"({len(rows) - len(kept)} dropped: Malinois requires a fixed insert length)")

seqs = [r["sequence"] for r in kept]
measured = {c: [float(r[f"{c}_log2FC"]) for r in kept] for c in CELLS}

# --- score ------------------------------------------------------------------

print(f"\nscoring {len(seqs)} sequences on CPU ...", flush=True)
t0 = time.perf_counter()
out = run_malinois_score(
    MalinoisScoreInput(sequences=seqs),
    MalinoisScoreConfig(cell_types=CELLS, device="cpu", batch_size=64),
)
elapsed = time.perf_counter() - t0
print(f"done in {elapsed:.1f}s ({1000 * elapsed / len(seqs):.1f} ms per sequence)")

pred = {c: [] for c in CELLS}
for res in out.results:
    d = res.scores.model_dump() if hasattr(res.scores, "model_dump") else dict(res.scores)
    for c in CELLS:
        pred[c].append(float(d[c]))

# --- 1. pipeline check ------------------------------------------------------

print("\n" + "=" * 68)
print("1. PIPELINE CHECK - predicted vs measured on held-out chr 7/13")
print("   (Gosai et al report Pearson r about 0.88 here)")
print("=" * 68)
print(f"{'cell':<8} {'Pearson r':>10} {'Spearman':>10}")
for c in CELLS:
    pr = pearsonr(pred[c], measured[c])[0]
    sr = spearmanr(pred[c], measured[c])[0]
    print(f"{c:<8} {pr:>10.3f} {sr:>10.3f}")

# --- 2. single vs composed --------------------------------------------------


def mingap(values, target):
    """target minus the larger of the two off-target values, per sequence."""
    off = [c for c in CELLS if c != target]
    return [values[target][i] - max(values[off[0]][i], values[off[1]][i])
            for i in range(len(values[target]))]


print("\n" + "=" * 68)
print("2. RANKING MEASURED SPECIFICITY (MinGap)")
print("   single   = predicted target activity alone")
print("   composed = predicted target minus predicted max off-target")
print("=" * 68)
print(f"{'target':<8} {'single rho':>12} {'composed rho':>14} {'gain':>8}")
gains = []
for c in CELLS:
    truth = mingap(measured, c)
    single = spearmanr(pred[c], truth)[0]
    comp = spearmanr(mingap(pred, c), truth)[0]
    gains.append(comp - single)
    print(f"{c:<8} {single:>12.3f} {comp:>14.3f} {comp - single:>+8.3f}")

print(f"\nmean gain from composing: {sum(gains) / len(gains):+.3f}")
print("\nA clearly positive gain means composition helps rank real measured")
print("specificity, which is the premise the thesis would rest on.")
print("A gain near zero means the premise does not hold and the angle needs")
print("to change. Either way this number decides it.")

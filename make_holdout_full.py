"""Extract a held-out subsample for scoring.

The dataset ships Gosai's own partitions as HF splits: train / validation /
test. The test split is the chromosome holdout Malinois never trained on, so
scoring it is not circular. Applies the dataset's quality flag (all standard
errors <= 1) and writes a TSV.
"""

import random
from collections import Counter

from datasets import load_dataset

N = 70000
SEED = 0

ds = load_dataset("HuggingFaceBio/malinois-mpra-regression")
print("HF splits:", {k: len(v) for k, v in ds.items()})

test = ds["test"]
print("test chromosomes:", sorted({str(c) for c in test["chromosome"]}))

held = test.filter(lambda r: r["all_se_le_1"])
print(f"test rows with all_se_le_1: {len(held)} of {len(test)}")

idx = list(range(len(held)))
random.Random(SEED).shuffle(idx)
sub = held.select(sorted(idx[:N]))

cols = ["id", "chromosome", "sequence", "K562_log2FC", "HepG2_log2FC", "SKNSH_log2FC"]
with open("mpra_holdout_full.tsv", "w") as fh:
    fh.write("\t".join(cols) + "\n")
    for r in sub:
        fh.write("\t".join(str(r[c]) for c in cols) + "\n")

print(f"\nwrote mpra_holdout_full.tsv: {len(sub)} rows")
print("sequence lengths:", dict(Counter(len(r) for r in sub["sequence"])))
for c in ("K562_log2FC", "HepG2_log2FC", "SKNSH_log2FC"):
    v = sub[c]
    print(f"  {c}: min {min(v):.2f}  max {max(v):.2f}  mean {sum(v)/len(v):.3f}")

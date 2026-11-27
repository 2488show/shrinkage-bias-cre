"""Encode the Gosai MPRA splits as compact arrays for training.

Sequences are stored as uint8 codes (0-3), one-hot is done per batch on the
device. 668k x 200 bytes is 134 MB, versus 2.1 GB if one-hot were stored.

Same filters on every split: exactly 200 bp, and the dataset's own quality
flag (all three standard errors <= 1). Both training arms see identical data,
which is what makes the later comparison fair.
"""

import numpy as np
from datasets import load_dataset

MAP = {"A": 0, "C": 1, "G": 2, "T": 3}

ds = load_dataset("HuggingFaceBio/malinois-mpra-regression")
print({k: len(v) for k, v in ds.items()})

for split in ("train", "validation", "test"):
    d = ds[split].filter(lambda r: len(r["sequence"]) == 200 and r["all_se_le_1"],
                         num_proc=8)
    n = len(d)
    X = np.zeros((n, 200), dtype=np.uint8)
    bad = 0
    for i, s in enumerate(d["sequence"]):
        try:
            X[i] = [MAP[c] for c in s]
        except KeyError:
            bad += 1
    Y = np.stack([np.asarray(d[f"{c}_log2FC"], dtype=np.float32)
                  for c in ("K562", "HepG2", "SKNSH")], axis=1)
    np.save(f"X_{split}.npy", X)
    np.save(f"Y_{split}.npy", Y)
    print(f"{split:<11} {n:>7} seqs  X {X.shape} {X.nbytes/1e6:.0f} MB  "
          f"Y {Y.shape}  non-ACGT rows {bad}")

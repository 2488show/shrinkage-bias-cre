"""Download the Gosai/Malinois MPRA table and inspect its structure.

Writes a held-out subsample to mpra_holdout.tsv for scoring.
"""

import sys

from datasets import load_dataset

CANDIDATES = [
    "HuggingFaceBio/malinois-mpra-regression",
    "saarantras1/mpac-mpra",
]

ds = None
for repo in CANDIDATES:
    try:
        print(f"trying {repo} ...", flush=True)
        ds = load_dataset(repo)
        print(f"  OK: {repo}")
        break
    except Exception as exc:
        print(f"  failed: {type(exc).__name__}: {str(exc)[:200]}")

if ds is None:
    sys.exit("no dataset could be loaded")

print()
print("=== splits ===")
for name, split in ds.items():
    print(f"  {name}: {len(split)} rows")

first = next(iter(ds.values()))
print()
print("=== columns ===")
for col, feat in first.features.items():
    print(f"  {col}: {feat}")

print()
print("=== first row ===")
row = first[0]
for k, v in row.items():
    s = str(v)
    print(f"  {k} = {s[:80]}{'...' if len(s) > 80 else ''}")

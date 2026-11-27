"""Chapter 3: does training ON the composed objective beat composing?

Everyone in this field trains per-cell activity regressors and then takes a
difference to get specificity. Chapters 1 and 2 showed that difference loses
about 21% of the accuracy its components have, and that no post-hoc
recomposition recovers it. The remaining explanation is that the loss is
baked in by WHAT the model was trained to predict.

Two arms, identical in every respect except the training target:

  compose : 3 outputs = per-cell log2FC. MinGap formed afterwards as
            out[target] - max(out[off1], out[off2]).      <- current practice
  direct  : 3 outputs = the three MinGaps themselves. No composition.

Same backbone, same parameter count, same optimiser, same batches, same
seeds, same data, same loss. Targets are z-scored per arm so the two arms do
not differ merely because MinGap has a smaller scale than activity.

Arm `compose` also reports per-cell activity accuracy, which should land near
Malinois's 0.88 on this holdout. If it does not, the model is too weak and
no comparison between arms means anything.

Usage:
    PROTO_EPOCHS=20 PROTO_SEEDS=3 python train_arms.py
    PROTO_EPOCHS=1  PROTO_SEEDS=1 python train_arms.py   # timing probe
"""

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr

CELLS = ["K562", "HepG2", "SKNSH"]
EPOCHS = int(os.environ.get("PROTO_EPOCHS", "20"))
SEEDS = int(os.environ.get("PROTO_SEEDS", "3"))
BATCH = 256
LR = 1e-3
PATIENCE = 6
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"device={DEV}  epochs={EPOCHS}  seeds={SEEDS}", flush=True)

# --- data -------------------------------------------------------------------

X = {s: np.load(f"X_{s}.npy") for s in ("train", "validation", "test")}
Y = {s: np.load(f"Y_{s}.npy") for s in ("train", "validation", "test")}
print({s: X[s].shape[0] for s in X})


def mingaps(y):
    """(n,3) per-cell values -> (n,3) MinGap, one column per target cell."""
    out = np.empty_like(y)
    for i in range(3):
        off = [j for j in range(3) if j != i]
        out[:, i] = y[:, i] - np.maximum(y[:, off[0]], y[:, off[1]])
    return out


TARGETS = {"compose": {s: Y[s] for s in Y},
           "direct": {s: mingaps(Y[s]) for s in Y}}

# ground truth for scoring, identical for both arms
TRUE_GAP = mingaps(Y["test"])


def onehot(codes):
    """(b,200) uint8 -> (b,4,200) float on device."""
    t = torch.as_tensor(codes, dtype=torch.long, device=DEV)
    return torch.nn.functional.one_hot(t, 4).permute(0, 2, 1).float()


def revcomp(codes):
    """Reverse complement of integer-coded DNA (A=0,C=1,G=2,T=3)."""
    return (3 - codes)[:, ::-1]


def augment(codes, rng):
    """Randomly reverse-complement half the batch. MPRA activity is strand
    agnostic, so this is a label-preserving augmentation; Malinois trained
    with reverse complements too. Costs no extra compute per epoch."""
    flip = rng.random(len(codes)) < 0.5
    out = codes.copy()
    out[flip] = revcomp(codes[flip])
    return out


# --- model ------------------------------------------------------------------


class Basset(nn.Module):
    """Compact Basset-style CNN: three conv blocks, two dense layers."""

    def __init__(self, out_dim=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, 128, 15, padding=7), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(128, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, out_dim),
        )

    def forward(self, x):
        return self.head(self.conv(x))


def run(arm, seed):
    """Train one arm with one seed; return test-set MinGap correlations."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    tgt = TARGETS[arm]
    mu = tgt["train"].mean(0)
    sd = tgt["train"].std(0)
    z = {s: (tgt[s] - mu) / sd for s in tgt}

    model = Basset().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=2)
    lossf = nn.MSELoss()
    n = X["train"].shape[0]
    rng = np.random.default_rng(seed)

    best, best_state, stale = float("inf"), None, 0
    for ep in range(EPOCHS):
        model.train()
        order = rng.permutation(n)
        t0, tot = time.perf_counter(), 0.0
        for b in range(0, n, BATCH):
            idx = order[b:b + BATCH]
            xb = onehot(augment(X["train"][idx], rng))
            yb = torch.as_tensor(z["train"][idx], device=DEV)
            opt.zero_grad()
            l = lossf(model(xb), yb)
            l.backward()
            opt.step()
            tot += l.detach().item() * len(idx)

        model.eval()
        vs = []
        with torch.no_grad():
            for b in range(0, X["validation"].shape[0], 1024):
                xb = onehot(X["validation"][b:b + 1024])
                yb = torch.as_tensor(z["validation"][b:b + 1024], device=DEV)
                vs.append(float(lossf(model(xb), yb)) * xb.shape[0])
        vl = sum(vs) / X["validation"].shape[0]
        print(f"  [{arm} s{seed}] epoch {ep + 1:>2}  train {tot / n:.4f}  "
              f"val {vl:.4f}  {time.perf_counter() - t0:.0f}s", flush=True)

        sched.step(vl)
        if vl < best - 1e-4:
            best, stale = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"  [{arm} s{seed}] early stop at epoch {ep + 1}", flush=True)
                break

    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for b in range(0, X["test"].shape[0], 1024):
            preds.append(model(onehot(X["test"][b:b + 1024])).cpu().numpy())
    raw = np.concatenate(preds) * sd + mu

    gap = raw if arm == "direct" else mingaps(raw)
    res = {"gap_pearson": {}, "gap_spearman": {}}
    for i, c in enumerate(CELLS):
        res["gap_pearson"][c] = float(pearsonr(gap[:, i], TRUE_GAP[:, i])[0])
        res["gap_spearman"][c] = float(spearmanr(gap[:, i], TRUE_GAP[:, i])[0])
    if arm == "compose":
        res["activity_pearson"] = {
            c: float(pearsonr(raw[:, i], Y["test"][:, i])[0]) for i, c in enumerate(CELLS)
        }
    return res


# --- run --------------------------------------------------------------------

all_res = {}
for arm in ("compose", "direct"):
    all_res[arm] = [run(arm, s) for s in range(SEEDS)]

with open("arms_results_v2.json", "w") as fh:
    json.dump(all_res, fh, indent=2)

print("\n" + "=" * 70)
print("TEST-SET MinGap ACCURACY  (mean +/- SD over seeds)")
print("=" * 70)
print(f"{'arm':<10}" + "".join(f"{c:>13}" for c in CELLS) + f"{'mean':>10}")
for stat in ("gap_pearson", "gap_spearman"):
    print(f"-- {stat}")
    for arm in ("compose", "direct"):
        per = [[r[stat][c] for r in all_res[arm]] for c in CELLS]
        cells = "".join(f"{np.mean(v):>8.3f}±{np.std(v):<4.3f}" for v in per)
        print(f"{arm:<10}{cells}{np.mean(per):>10.3f}")

if "activity_pearson" in all_res["compose"][0]:
    act = [[r["activity_pearson"][c] for r in all_res["compose"]] for c in CELLS]
    print("\nsanity: compose arm per-cell activity Pearson "
          f"{', '.join(f'{c}={np.mean(v):.3f}' for c, v in zip(CELLS, act))}")
    print("(Malinois reaches about 0.88 on this holdout)")

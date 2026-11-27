"""Score the Chapter 1 10K subsample with alphaMPRA (AlphaGenome fine-tuned on Gosai).

Benchmark 20 sequences first, then score all 10K if feasible.
Compute per-cell Pearson, MinGap Pearson, relative drop, and Ch1 diagnostics.
"""

import csv
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import pearsonr

CELLS = ["K562", "HepG2", "SKNSH"]

MPRA_UPSTREAM = (
    "ACGAAAATGTTGGATGCTCATACTCGTCCTTTTTCAATATTATTGAAGCATTTATCAGGGTTACTA"
    "GTACGTCTCTCAAGGATAAGTAAGTAATATTAAGGTACGGGAGGTATTGGACAGGCCGCAATAAA"
    "ATATCTTTATTTTCATTACATCTGTGTGTTGGTTTTTTGTGTGAATCGATAGTACTAACATACGC"
    "TCTCCATCAAAACAAAACGAAACAAAACAAACTAGCAAAATAGGCTGTCCCCAGTGCAAGTGCAGG"
    "TGCCAGAACATTTCTCTGGCCTAACTGGCCGCTTGACG"
)
MPRA_DOWNSTREAM = (
    "CACTGCGGCTCCTGCGATCTAACTGGCCGGTACCTGAGCTCGCTAGCCTCGAGGATATCAAGATC"
    "TGGCCTCGGCGGCCAAGCTTAGACACTAGAGGGTATATAATGGAAGCTCGACTTCCAGCTTGGCAA"
    "TCCGGTACTGTTGGTAAAGCCACCATGGTGAGCAAGGGCGAGGAGCTGTTCACCGGGGTGGTGCC"
    "CATCCTGGTCGAGCTGGACGGCGACGTAAACGGCCACAAGTTCAGCGTGTCCGGCGAGGGCGAGG"
    "GCGATGCCACCTACGGCAAGCTGACCCTGAAGTTCATCT"
)

FLANK_5 = MPRA_UPSTREAM[-200:]
FLANK_3 = MPRA_DOWNSTREAM[:200]
assert len(FLANK_5) == 200
assert len(FLANK_3) == 200

NUC_LUT = np.full(256, -1, dtype=np.int8)
for i, c in enumerate("ACGT"):
    NUC_LUT[ord(c)] = i
    NUC_LUT[ord(c.lower())] = i


def encode_sequences(seqs: list[str]) -> np.ndarray:
    """One-hot encode 200bp inserts with flanks -> (B, 600, 4) float32."""
    B = len(seqs)
    oh = np.zeros((B, 600, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        assert len(s) == 200, f"Sequence {i} has length {len(s)}, expected 200"
        full = FLANK_5 + s.upper() + FLANK_3
        indices = NUC_LUT[np.frombuffer(full.encode(), dtype=np.uint8)]
        valid = indices >= 0
        oh[i, np.where(valid)[0], indices[valid]] = 1.0
    return oh


def load_data():
    """Load the Chapter 1 10K subsample."""
    rows = list(csv.DictReader(open("ch1_10k_sequences.tsv"), delimiter="\t"))
    seqs = [r["sequence"] for r in rows]
    measured = {c: np.array([float(r[f"{c}_log2FC"]) for r in rows]) for c in CELLS}
    return seqs, measured


def load_malinois_preds():
    """Load Malinois predictions from preds.tsv."""
    rows = list(csv.DictReader(open("preds.tsv"), delimiter="\t"))
    p = {c: np.array([float(r[f"p_{c}"]) for r in rows]) for c in CELLS}
    m = {c: np.array([float(r[f"m_{c}"]) for r in rows]) for c in CELLS}
    return p, m


class GosaiPredictor:
    """Minimal predictor following the alphaMPRA notebook pattern."""

    def __init__(self, model, checkpoint_name: str, stage: str = "stage2"):
        from alphagenome_ft_mpra.hub import download
        from alphagenome.models import dna_model as ag_dna_model
        from alphagenome_research.model import dna_model as research_dna_model

        ckpt_dir = download(checkpoint_name)
        config_path = os.path.join(ckpt_dir, stage, "config.json")
        with open(config_path) as f:
            cfg = json.load(f)
        self.head = cfg["custom_heads"][0]

        organism = ag_dna_model.Organism.HOMO_SAPIENS
        self.org_idx = research_dna_model.convert_to_organism_index(organism)
        self.strand_reindexing = jax.device_put(
            model._metadata[organism].strand_reindexing
        )
        self.params = model._params
        self.state = model._state
        self.model = model

    def _forward(self, x: jnp.ndarray) -> np.ndarray:
        out = self.model._predict(
            self.params,
            self.state,
            x,
            self.org_idx,
            requested_outputs=None,
            negative_strand_mask=jnp.zeros(x.shape[0], dtype=jnp.bool_),
            strand_reindexing=self.strand_reindexing,
        )
        return np.array(out[self.head]).reshape(x.shape[0])

    def predict_sequences(
        self, seqs: list[str], rc_average: bool = True, batch_size: int = 64
    ) -> np.ndarray:
        oh = encode_sequences(seqs)
        preds = []
        for i in range(0, len(oh), batch_size):
            x = jnp.array(oh[i : i + batch_size])
            p = self._forward(x)
            if rc_average:
                x_rc = x[:, ::-1, ::-1]
                p_rc = self._forward(x_rc)
                p = (p + p_rc) / 2.0
            preds.append(p)
        result = np.concatenate(preds)
        assert result.shape == (len(seqs),)
        assert np.all(np.isfinite(result))
        return result


def mingap(vals: dict, target: str) -> np.ndarray:
    off = [c for c in CELLS if c != target]
    return vals[target] - np.maximum(vals[off[0]], vals[off[1]])


def run_diagnostics(pred: dict, measured: dict, label: str):
    """Ch1 diagnostics: error correlation, SD ratio, error-signal correlation."""
    err = {c: pred[c] - measured[c] for c in CELLS}

    print(f"\n{'=' * 70}")
    print(f"DIAGNOSTICS: {label}")
    print(f"{'=' * 70}")

    # Per-cell and MinGap Pearson
    print(f"\n--- Pearson r ---")
    pc_rs = []
    for c in CELLS:
        r = pearsonr(pred[c], measured[c])[0]
        pc_rs.append(r)
        print(f"  {c} per-cell: {r:.4f}")
    mg_rs = []
    for c in CELLS:
        r = pearsonr(mingap(pred, c), mingap(measured, c))[0]
        mg_rs.append(r)
        print(f"  {c} MinGap:   {r:.4f}")

    mean_pc = np.mean(pc_rs)
    mean_mg = np.mean(mg_rs)
    rel_drop = (mean_mg - mean_pc) / mean_pc * 100
    print(f"\n  Mean per-cell: {mean_pc:.4f}")
    print(f"  Mean MinGap:   {mean_mg:.4f}")
    print(f"  Relative drop: {rel_drop:+.1f}%")

    # A. Signal spread
    print(f"\n--- A. Signal spread (measured) ---")
    act_sds = [measured[c].std() for c in CELLS]
    mg_sds = [mingap(measured, c).std() for c in CELLS]
    print(f"  Mean activity SD:  {np.mean(act_sds):.3f}")
    print(f"  Mean MinGap SD:    {np.mean(mg_sds):.3f}")
    print(f"  Ratio:             {np.mean(mg_sds) / np.mean(act_sds):.3f}")

    # B. Cross-cell error correlation
    print(f"\n--- B. Cross-cell error correlation ---")
    pairs = [("K562", "HepG2"), ("K562", "SKNSH"), ("HepG2", "SKNSH")]
    for c1, c2 in pairs:
        r = pearsonr(err[c1], err[c2])[0]
        print(f"  corr(err_{c1}, err_{c2}): {r:+.3f}")

    # C. Predicted vs measured MinGap SD
    print(f"\n--- C. Predicted vs measured MinGap SD ---")
    for c in CELLS:
        pred_mg_sd = mingap(pred, c).std()
        meas_mg_sd = mingap(measured, c).std()
        ratio = pred_mg_sd / meas_mg_sd
        print(f"  {c}: pred SD={pred_mg_sd:.3f}, meas SD={meas_mg_sd:.3f}, ratio={ratio:.3f}")

    # D. Error-signal correlation
    print(f"\n--- D. Error-signal correlation ---")
    for c in CELLS:
        # Per-cell
        r_act = pearsonr(err[c], measured[c])[0]
        # MinGap
        mg_err = mingap(pred, c) - mingap(measured, c)
        mg_sig = mingap(measured, c)
        r_mg = pearsonr(mg_err, mg_sig)[0]
        print(f"  {c}: per-cell err~signal r={r_act:+.3f}, MinGap err~signal r={r_mg:+.3f}")

    return mean_pc, mean_mg, rel_drop


def main():
    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")

    seqs, measured = load_data()
    malinois_pred, _ = load_malinois_preds()

    from alphagenome_ft_mpra.hub import load_pretrained

    base_ckpt = os.environ.get(
        "ALPHAGENOME_BASE_WEIGHTS",
        os.path.expanduser(
            "~/.cache/huggingface/hub/models--google--alphagenome-all-folds/"
            "snapshots/a8f293a76ee73d5b57f3bf2ae146510589fcf187"
        ),
    )

    predictors = {}
    for cell in CELLS:
        name = f"Gosai-{cell}-optimal"
        print(f"Loading {name}...", flush=True)
        kwargs = {}
        if base_ckpt:
            kwargs["base_checkpoint_path"] = base_ckpt
        model = load_pretrained(name, **kwargs)
        predictors[cell] = GosaiPredictor(model, name)
        print(f"  {name} loaded ({model.count_parameters():,} params)")

    # --- BENCHMARK: 20 sequences ---
    print(f"\n{'=' * 70}")
    print("BENCHMARK: 20 sequences with RC averaging")
    print(f"{'=' * 70}")

    bench_seqs = seqs[:20]
    t0 = time.perf_counter()
    for cell in CELLS:
        _ = predictors[cell].predict_sequences(bench_seqs, rc_average=True, batch_size=64)
    elapsed = time.perf_counter() - t0
    ms_per_seq = elapsed / 20 * 1000
    print(f"  20 seqs x 3 cells: {elapsed:.1f}s ({ms_per_seq:.0f} ms/seq for 3-cell scoring)")
    est_10k = ms_per_seq * 10000 / 1000 / 60
    est_10k_min = est_10k
    print(f"  Extrapolation for 10K: {est_10k:.0f} min ({est_10k/60:.1f} h)")

    if est_10k_min > 600:
        print(f"\n  WARNING: estimated {est_10k/60:.1f}h exceeds 10h budget. Stopping.")
        sys.exit(1)

    # --- FULL 10K SCORING ---
    print(f"\n{'=' * 70}")
    print("SCORING: 10,000 sequences")
    print(f"{'=' * 70}")

    alpha_pred = {}
    for cell in CELLS:
        name = f"Gosai-{cell}-optimal"
        print(f"  Scoring {cell}...", flush=True)
        t0 = time.perf_counter()
        alpha_pred[cell] = predictors[cell].predict_sequences(
            seqs, rc_average=True, batch_size=64
        )
        elapsed = time.perf_counter() - t0
        print(f"    {cell}: {elapsed:.1f}s ({elapsed/10000*1000:.0f} ms/seq)")

    # Save predictions
    with open("alphampra_preds_10k.tsv", "w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow([f"ap_{c}" for c in CELLS])
        for i in range(len(seqs)):
            w.writerow([alpha_pred[c][i] for c in CELLS])
    print("Saved alphampra_preds_10k.tsv")

    # --- RESULTS ---
    print(f"\n{'=' * 70}")
    print("ALPHAMPRA RESULTS")
    print(f"{'=' * 70}")
    am_pc, am_mg, am_drop = run_diagnostics(alpha_pred, measured, "alphaMPRA")

    print(f"\n{'=' * 70}")
    print("MALINOIS RESULTS (from preds.tsv, same 10K sequences)")
    print(f"{'=' * 70}")
    ml_pc, ml_mg, ml_drop = run_diagnostics(malinois_pred, measured, "Malinois")

    # --- THREE-POINT TREND ---
    print(f"\n{'=' * 70}")
    print("THREE-PREDICTOR TREND")
    print(f"{'=' * 70}")
    print(f"{'Predictor':<20} {'Per-cell r':>12} {'MinGap r':>12} {'Rel. drop':>12}")
    print("-" * 60)
    # Our CNN from Ch3 v2
    print(f"{'Compact CNN':<20} {'0.683':>12} {'0.323':>12} {'-52.7%':>12}")
    print(f"{'Malinois':<20} {ml_pc:>12.4f} {ml_mg:>12.4f} {ml_drop:>+12.1f}%")
    print(f"{'alphaMPRA':<20} {am_pc:>12.4f} {am_mg:>12.4f} {am_drop:>+12.1f}%")

    print(f"\nIf relative drop DECREASES with better per-cell r:")
    print(f"  -> 'The cost of composing decreases with predictor quality'")
    print(f"If relative drop stays ~constant:")
    print(f"  -> 'The composition cost is architecture-independent (~21%)'")


if __name__ == "__main__":
    main()

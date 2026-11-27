# Error Covariance and the Composition Cost in Cell-Type-Specific Regulatory Sequence Design

Master's thesis (FU Berlin, Bioinformatics). Computational analysis only — no wet-lab experiments.

## What this is about

Every method in cell-type-specific CRE design optimises **MinGap** (target cell activity minus max non-target activity), but reports accuracy on **per-cell** predictions. These are different quantities. Composing per-cell predictions into MinGap costs 21% in Pearson correlation for Malinois, and the cost is determined by the per-cell error covariance structure propagated through the max operator.

## Key findings

1. **The composition cost is 21%** for Malinois (per-cell *r* = 0.885 → MinGap *r* = 0.699)
2. **Post-hoc recomposition does not help** — four methods, best gain +0.002 Spearman
3. **Training directly on MinGap does not help** at production accuracy levels (Δ = +0.001 on 10K)
4. **The cost scales with predictor quality** — 49% (compact CNN) → 21% (Malinois) → 15% (alphaMPRA)
5. **Error covariance is sufficient** to reproduce the observed cost (residual Δ = +0.005)

## Repository structure

```
├── thesis_draft.md              # Full thesis text
├── calibrate.py                 # Chapter 2: recomposition methods
├── train_arms_v2.py             # Chapter 3: compact CNN ablation (compose vs direct)
├── train_malinois_arms.py       # Chapter 3: Malinois fair ablation
├── score_alphampra.py           # Chapter 4: alphaMPRA scoring
├── score_holdout.py             # Chapter 1: Malinois holdout scoring
├── prep_arrays.py               # Data preprocessing (TSV → .npy)
├── arms_results_v2.json         # Compact CNN results with hyperparameters
├── malinois_ft_results/         # Malinois FT results (6 JSONs + logs)
├── preds.tsv                    # Malinois 10K predictions
├── alphampra_preds_10k.tsv      # alphaMPRA 10K predictions
├── cnn_preds_10k.tsv            # Compact CNN 10K predictions
└── ch1_10k_sequences.tsv        # 10K subsample sequence definitions
```

## Data

Training data is from [Gosai et al. (2024)](https://doi.org/10.1038/s41586-024-08070-z), *Nature* 634:1211–1220. The `.npy` arrays (gitignored, ~145 MB) can be regenerated from the Gosai lentiMPRA dataset using `prep_arrays.py`.

## Models

- **Malinois** — BassetBranched CNN from [boda2](https://github.com/sjgosai/boda2) (AGPL-3.0 + MIT)
- **Compact CNN** — 239K-parameter Basset-style CNN trained from scratch
- **alphaMPRA** — AlphaGenome fine-tunes from [google-deepmind/alphagenome](https://github.com/google-deepmind/alphagenome). See NOTICE for license restrictions.

## Requirements

- Python 3.12
- PyTorch (MPS or CUDA)
- numpy, scipy
- For alphaMPRA: JAX, alphagenome-ft-mpra (see `score_alphampra.py`)

## License

Code in this repository is MIT licensed. See LICENSE.

Third-party model weights have their own licenses — see NOTICE.

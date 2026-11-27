# Error Covariance and the Composition Cost in Cell-Type-Specific Regulatory Sequence Design

Master's thesis (FU Berlin, Bioinformatics). Computational analysis only — no wet-lab experiments.

## What this is about

Every method in cell-type-specific CRE design optimises **MinGap** (target cell activity minus max non-target activity), but reports accuracy on **per-cell** predictions. These are different quantities. Composing per-cell predictions into MinGap costs 21% in Pearson correlation for Malinois, and the cost is determined by the per-cell error covariance structure propagated through the max operator.

## Key findings

1. **The composition cost is 21%** for Malinois (per-cell *r* = 0.885 → MinGap *r* = 0.699)
2. **Post-hoc recomposition does not help** — four methods, best gain +0.002 Spearman
3. **Training directly on MinGap does not help** at production accuracy levels. The direct-training arm's MinGap Pearson exceeds the compose arm's by Δ = +0.001 on 10K sequences [−0.003, +0.005], a CI that includes zero; on 60K the CI barely excludes zero (Δ = +0.003 [+0.001, +0.004]). The sign flip under sample-size change demonstrates negligibility. The interpretation thresholds for this ablation were written down before the results were known.
4. **The cost scales with predictor quality** — 49% (compact CNN) → 21% (Malinois) → 15% (alphaMPRA)
5. **Error covariance is sufficient** to reproduce the observed cost (residual Δ = +0.005)

## Limitations

All results derive from one dataset (Gosai lentiMPRA, 776,474 sequences), three cell lines (K562, HepG2, SK-N-SH), and episomal MPRA readouts. No designed sequences were synthesised or tested experimentally. The composition cost is specific to the MinGap metric and the max operator; other specificity formulations would produce different error propagation. The multi-task versus single-task comparison (finding 5) confounds architecture with model scale (4.1M shared versus 454M × 3 independent); the error-correlation advantage of shared-trunk models is a mechanism consistent with the data and a hypothesis worth testing directly, not an established result.

## Reproducing the results

All commands assume the working directory is the repository root. Hardware: Apple M4 with 16 GB (MPS backend). Runtimes are approximate.

### 1. Environment setup

```bash
python3.12 -m venv venv312
source venv312/bin/activate
pip install torch numpy scipy
```

For alphaMPRA (Chapter 4), a separate JAX environment is needed:

```bash
python3.12 -m venv venv_jax
source venv_jax/bin/activate
pip install jax jaxlib scipy numpy
pip install git+https://github.com/Al-Murphy/alphagenome_FT_MPRA
```

The base AlphaGenome weights at [google/alphagenome-all-folds](https://huggingface.co/google/alphagenome-all-folds) are access-gated; you must accept the terms on HuggingFace and run `huggingface-cli login` before alphaMPRA can load them.

### 2. Data preparation

Download the Gosai lentiMPRA supplementary data, then:

```bash
./venv312/bin/python prep_arrays.py          # ~2 min; produces X_train.npy, Y_train.npy, etc.
```

The 10K subsample definition (`ch1_10k_sequences.tsv`) is tracked in git; the `.npy` arrays are gitignored.

### 3. Chapter 1 — composition cost measurement

```bash
./venv312/bin/python score_holdout.py         # ~5 min; scores Malinois on 10K, produces preds.tsv
```

Expected output: per-cell *r* ≈ 0.885, MinGap *r* ≈ 0.699, relative drop ≈ −21%.

### 4. Chapter 2 — recomposition methods

```bash
./venv312/bin/python calibrate.py             # ~1 min; 5-fold cross-fit on 10K
```

Expected output: best Spearman gain ≈ +0.002 (nonlinear features), all others ≤ +0.001.

### 5. Chapter 3 — training objective ablation

Compact CNN (pre-TTA, full 60K test set):

```bash
PROTO_EPOCHS=20 PROTO_SEEDS=3 ./venv312/bin/python train_arms_v2.py   # ~40 min
```

Malinois fair ablation (requires pretrained checkpoint):

```bash
./venv312/bin/python train_malinois_arms.py --mode compose --seed 42   # ~6 hrs per seed
./venv312/bin/python train_malinois_arms.py --mode direct  --seed 42
# Repeat for seeds 123, 456
```

Results are written to `arms_results_v2.json` and `malinois_ft_results/*.json`.

### 6. Chapter 4 — cross-architecture comparison

```bash
./venv_jax/bin/python -I score_alphampra.py   # ~50 min (308 ms/seq × 10K × 2 for RC)
```

Expected output: alphaMPRA per-cell *r* ≈ 0.926, MinGap *r* ≈ 0.790, relative drop ≈ −15%.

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
├── ch1_10k_sequences.tsv        # 10K subsample sequence definitions
└── exploratory/                 # Unrelated earlier experiments
```

## Data

Training data is from [Gosai et al. (2024)](https://doi.org/10.1038/s41586-024-08070-z), *Nature* 634:1211–1220. The `.npy` arrays (gitignored, ~145 MB) can be regenerated from the Gosai lentiMPRA dataset using `prep_arrays.py`.

## Models

- **Malinois** — BassetBranched CNN from [boda2](https://github.com/sjgosai/boda2). Architecture code is MIT-licensed (boda2 uses a split license: MIT for model/architecture code, AGPL-3.0 for the rest of the repository).
- **Compact CNN** — 239K-parameter Basset-style CNN trained from scratch
- **alphaMPRA** — AlphaGenome encoder fine-tuned on Gosai lentiMPRA data (Murphy, Durán & Koo, 2026). Code: [Al-Murphy/alphagenome_FT_MPRA](https://github.com/Al-Murphy/alphagenome_FT_MPRA). Fine-tuned checkpoints: [Al-Murphy/alphagenome-encoder-ft](https://huggingface.co/Al-Murphy/alphagenome-encoder-ft) (Gosai-K562-optimal, Gosai-HepG2-optimal, Gosai-SKNSH-optimal; JAX format). Base model: [google-deepmind/alphagenome](https://github.com/google-deepmind/alphagenome) (access-gated). Preprocessing and like-for-like comparison framework: [graceoualline/alphaMPRA](https://github.com/graceoualline/alphaMPRA). See NOTICE for license restrictions.

## Requirements

- Python 3.12
- PyTorch (MPS or CUDA)
- numpy, scipy
- For alphaMPRA: JAX, alphagenome-ft-mpra (`pip install git+https://github.com/Al-Murphy/alphagenome_FT_MPRA`), and access to [google/alphagenome-all-folds](https://huggingface.co/google/alphagenome-all-folds) (gated; accept terms first)

## License

Code in this repository is MIT licensed. See LICENSE.

Third-party model weights have their own licenses — see NOTICE.

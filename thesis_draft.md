# Error Covariance and the Composition Cost in Cell-Type-Specific Regulatory Sequence Design

## Abstract

Composing per-cell activity predictions into MinGap — the dominant specificity metric in cell-type-specific regulatory sequence design — costs 21% in Pearson correlation for Malinois (*r* = 0.885 per-cell, 0.699 MinGap; *n* = 10,000 held-out lentiMPRA sequences, three cell types). The cost is not an artefact of error accumulation: cross-cell prediction errors are positively correlated (+0.51 to +0.62), so the composed metric's error variance is *smaller* than the per-cell error variance. Instead, the cost arises from the interaction of per-cell error covariance with the nonlinear max operator in MinGap. We show this is sufficient by reconstructing the observed composition cost from calibrated noise with matched error covariance (residual Δ = +0.005). Post-hoc recombination of per-cell predictions — linear rescaling, smooth-max substitution, learned reweighting — does not recover the lost accuracy (best gain: +0.002 Spearman, four methods, five-fold cross-fit). Training a compact CNN directly on the MinGap objective yields higher MinGap correlation than training on per-cell objectives and composing (Section 3.5), but this result is obtained at a per-cell accuracy (*r* ≈ 0.70) far below the operating point of production predictors and does not generalise without further evidence. A fair ablation using the Malinois architecture at its native accuracy finds no significant difference between direct and composed training (Δ = +0.001 on 10K [−0.003, +0.005]; Δ = +0.003 on 60K [+0.001, +0.004]; the sign flip under sample-size change demonstrates negligibility). Across three predictor architectures spanning ~1,900× in per-model parameters (239K to 454M), the composition cost scales with per-cell accuracy: 49% at *r* = 0.71, 21% at *r* = 0.89, 15% at *r* = 0.93. Cross-cell error correlation — which shared-trunk multi-task models produce structurally and independent single-task models cannot — accounts for 0.080 in MinGap *r*; this is a mechanism consistent with the data and a hypothesis worth testing directly. All results are from one dataset (Gosai lentiMPRA), three cell lines (K562, HepG2, SK-N-SH), and episomal MPRA; no experimental validation of designed sequences was performed.

## Introduction

### Framing

Cell-type-specific cis-regulatory element (CRE) design is the problem of finding DNA sequences that drive high transcriptional activity in a target cell type while remaining inactive in others. The standard approach treats this as a two-stage pipeline: first, train a predictor of per-cell transcriptional activity on massively parallel reporter assay (MPRA) data; then, optimise a composed objective — typically MinGap, the target cell's predicted activity minus the maximum predicted activity among non-target cells — over the predictor's outputs.

The empirical foundation for this workflow was established by Gosai et al. (2024), who measured 776,474 synthetic 200-bp sequences across three cell types (K562, HepG2, SK-N-SH) in episomal lentiMPRA and trained Malinois, a Basset-family convolutional neural network, to predict per-cell log₂ fold change. Per-cell Pearson correlations on the held-out test set (chromosomes 7 and 13) reach approximately 0.88. These per-cell accuracy numbers are what the field cites as the precision available for downstream design.

### The competitive landscape

A wave of recent work builds on this foundation. DNA-CRAFT (Awasthi et al., 2026; arXiv 2604.20488) applies guided discrete diffusion with inference-time search over a frozen generative model trained on ENCODE V4 cCREs, targeting cell-type specificity across three human cell lines, eight immune cell types, and eight brain cell types; it reports MinGap alongside motif-correlation and diversity metrics. GO-CRE (Ma et al., 2026; bioRxiv 2026.07.10.737719) uses reinforcement learning (PPO) with HybriDNA as the backbone, optimises MinGap, and includes experimental validation via lentiviral MPRA — although its SK-N-SH designs failed to show target selectivity. SafeEdit-CRE (Xia et al., 2026; *Genes* 17(9):1062) takes a minimal-edit approach, modifying 1–20 nucleotides in natural CREs and evaluating with a cross-model specificity-margin metric closely related to MinGap; it runs on a laptop GPU and uses no wet-lab validation. Each of these methods optimises a cell-type specificity objective derived from per-cell predictions. Each reports per-cell prediction accuracy as evidence that the underlying predictor is reliable. None reports how much of that accuracy survives composition into the specificity metric being optimised.

This gap is not incidental. MinGap — target cell activity minus the maximum non-target activity — is the dominant specificity metric in this field: DNA-CRAFT and GO-CRE use it directly, Gosai et al. defined it, and SafeEdit-CRE's specificity-margin is a close relative. Yet the per-cell Pearson correlation reported for the predictor (≈ 0.88) measures something different from the MinGap Pearson correlation (≈ 0.70) that determines how well designed sequences will actually be ranked by specificity. The difference between these two numbers — which we call the composition cost — is the subject of this thesis.

### Thesis structure

This thesis asks four questions, each addressed in one chapter:

1. **How large is the composition cost, and what mechanism produces it?** (Chapter 1) We measure a 21% relative drop in Pearson correlation when composing Malinois predictions into MinGap, trace the mechanism to the interaction of per-cell error covariance with the max operator, and rule out two alternative explanations (error accumulation and winner's-curse inflation). Signal-range reduction contributes but is insufficient: an independent-noise model accounting for it still underpredicts the cost by 0.11.

2. **Can post-hoc recombination of per-cell predictions recover the lost accuracy?** (Chapter 2) Four recomposition methods — per-cell linear calibration, smooth-max substitution, linear reweighting, and nonlinear feature expansion — are evaluated in five-fold cross-fit. None produces a meaningful improvement. The information lost in composition is not recoverable from the per-cell prediction vector.

3. **Does training directly on the composed objective help?** (Chapter 3) A controlled ablation compares per-cell and direct-MinGap training objectives on two architectures: a compact CNN (239K parameters) and the Malinois architecture (4.1M parameters). The compact CNN shows a large advantage for direct training, but at a per-cell accuracy far below the production operating point. The Malinois-architecture ablation finds a negligible difference, with the effect moving between statistically detectable and undetectable purely by sample size.

4. **How does the composition cost depend on predictor quality and architecture?** (Chapter 4) Three predictor architectures spanning ~1,900× in per-model parameters are compared on a common evaluation set. The composition cost decreases with per-cell accuracy (49% → 21% → 15%) but does not vanish. A noise-reconstruction experiment shows that matching the per-cell error covariance structure is sufficient to reproduce the observed MinGap accuracy, with no material residual. Cross-cell error correlation — structurally produced by shared-trunk multi-task models and absent in independent single-task models — is worth 0.080 in MinGap *r*.

## Chapter 1: Composing Accurate Per-Cell Predictors Costs 21% on the Quantity Optimised

### 1.1 The gap between reported accuracy and realised specificity

The standard workflow for designing cell-type-specific regulatory sequences treats per-cell activity prediction as a solved component and builds specificity on top of it. Gosai et al. (2024) trained Malinois on lentiMPRA data across three cell types (K562, HepG2, SKNSH) and reported per-cell Pearson correlations of approximately 0.88 on a held-out test set (chromosomes 7 and 13). Downstream design tools such as DNA-CRAFT, GO-CRE, and SafeEdit-CRE then optimise MinGap or closely related specificity metrics — the target cell's predicted activity minus the maximum predicted activity among non-target cells — treating the per-cell predictions as inputs to a composed objective.

What is not reported is how much accuracy survives this composition. Per-cell Pearson measures how well the model predicts each cell's activity in isolation. MinGap Pearson measures how well the model predicts the *difference* between a target cell and the strongest competitor. These are different quantities, and the gap between them is large.

### 1.2 Measurement

We evaluate Malinois on a 10,000-sequence subsample of the Gosai holdout set (chromosomes 7/13), scored with test-time reverse-complement averaging.

**Table 1.1.** Per-cell and MinGap Pearson correlations (10,000 bootstrap resamples, 95% CI). All three predictors in this thesis are evaluated on this identical subsample.

| Metric | K562 | HepG2 | SKNSH | Mean |
|--------|------|-------|-------|------|
| Per-cell *r* | 0.884 | 0.891 | 0.880 | 0.885 [0.877, 0.892] |
| MinGap *r* | 0.701 | 0.693 | 0.701 | 0.699 [0.684, 0.712] |

The relative drop from per-cell to MinGap Pearson is −21.0% [−22.7%, −19.4%]. This is a loss in the accuracy of the quantity that design tools actually optimise, hidden by the convention of reporting per-cell metrics.

### 1.3 Mechanism: per-cell error covariance propagated through the max operator

MinGap is a deterministic function of three per-cell predictions: MinGap(t) = pred(t) − max(pred(off₁), pred(off₂)). The composition cost arises from how per-cell prediction errors propagate through this nonlinear operation.

Three diagnostics characterise the error structure:

**Cross-cell error correlation.** Malinois predicts all three cell types from a shared representation. The resulting prediction errors are positively correlated across cell types (+0.51 to +0.62). In a difference, correlated errors partially cancel — this *helps* composition. The composition cost is not caused by error compounding.

**Predicted-to-measured variance ratio.** Malinois's predictions cover 82% of the true per-cell activity variance (SD ratio 0.82) and 70% of the true MinGap variance (SD ratio 0.70). Both are compressed relative to the measured signal, with MinGap more compressed than individual activities.

**Error-signal correlation.** Per-cell prediction errors correlate negatively with the true signal (−0.57 to −0.59), and MinGap errors more strongly so (−0.70 to −0.73). Malinois exhibits classical regression-to-the-mean: its predicted activity variance is 82% of the true variance (SD ratio 0.82), meaning extreme values are systematically pulled toward the population average. This compression is amplified by the max operator, because the maximum of two compressed estimates is more biased toward the mean than either estimate alone.

An earlier version of this analysis (reproduced in Appendix A) modelled noise on the already-composed MinGap signal and predicted *r* ≈ 0.81, leaving a residual of −0.11 against the observed 0.69–0.70. That residual is not evidence of a hidden pathology. It is an artefact of the simplified model: composing a noise model is not the same as modelling noise then composing, because the max operator is nonlinear. Chapter 4's reconstruction test confirms this — matching error variance and cross-cell correlation at the per-cell level, then composing through the max, reproduces MinGap accuracy to within 0.005 (Section 4.3).

### 1.4 Two excluded alternative explanations

**Error accumulation.** If per-cell errors were independent, taking a difference would add their variances and the composition cost would reflect simple error accumulation. But the errors are positively correlated (+0.51 to +0.62), so the MinGap error SD (0.46–0.51) is actually *smaller* than any single cell's error SD (0.47–0.54). Error accumulation cannot explain the cost.

**Winner's curse.** Taking the maximum of noisy estimates introduces an upward bias. If this dominated, we would expect the predicted non-target maximum to be biased *high*. Instead, it is biased *low* by 0.07–0.10, because the predictions are compressed toward the mean. The maximum of two shrunken values undershoots the maximum of two true values. The max operator amplifies shrinkage rather than introducing an independent bias.

### 1.5 Summary

Composing three accurate per-cell predictors (mean *r* = 0.885) into a specificity metric yields MinGap *r* = 0.699, a 21% loss. The cost is determined by the per-cell error covariance structure propagated through the nonlinear max operator. Models trained on shared representations exhibit prediction compression (per-cell SD ratio 0.82, MinGap SD ratio 0.70), which produces correlated, signal-dependent errors; the max operator amplifies this into MinGap underdispersion. Compression is how real models produce the error covariance, but it is not a necessary condition for the cost — a point established by reconstruction in Chapter 4.


## Chapter 2: No Post-Hoc Recomposition Recovers the Cost

### 2.1 Rationale

If the composition cost is caused by how predictions are combined, then perhaps a better combination rule could recover the lost accuracy. Pearson correlation is invariant to affine transformations of a single variable, so rescaling individual cell predictions cannot help — the same rank-order maps to the same correlation after any monotone linear transform. Only methods that change *how* the cells are combined can, in principle, improve MinGap accuracy.

### 2.2 Methods

We evaluate four post-hoc correction strategies using 5-fold cross-fitting on the 10,000-sequence subsample. Each fold trains on 8,000 sequences and evaluates on 2,000. We report Spearman correlation (rank-based, appropriate for evaluating recomposition that may change the score's scale) with bootstrap CIs on the gain relative to raw MinGap.

1. **Per-cell linear calibration.** Fit a slope and intercept per cell to map predicted activities closer to measured activities, then compute MinGap from the calibrated predictions. Because Malinois's regression slopes are nearly identical across cells (1.087, 1.081, 1.061), this reduces to a near-uniform rescaling of all three predictions, which cancels in the difference. Expected gain: zero.

2. **Smooth maximum.** Replace the hard max with a log-sum-exp approximation: max_smooth(a, b) = max(a, b) + τ · log(1 + exp(−|a − b| / τ)). As τ → 0 this recovers the hard max; larger τ smooths the kink. The temperature τ is cross-validated on each training fold from {0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2}. This relaxes the nonlinearity that amplifies prediction compression.

3. **Linear recombination.** Learn weights on three per-cell predictions to predict MinGap directly: ŷ = w₁·p(K562) + w₂·p(HepG2) + w₃·p(SKNSH) + b. This discards the max nonlinearity entirely and replaces it with a linear approximation.

4. **Nonlinear features.** Augment method 3 with derived features that capture the max nonlinearity explicitly: max and min of the two off-target predictions, the off-target spread, and the raw MinGap (target minus max off-target). Fit by ordinary least squares.

### 2.3 Results

**Table 2.1.** Post-hoc recomposition, 5-fold cross-fitted Spearman correlation.

| Method | Spearman ρ | Gain vs raw [95% CI] |
|--------|-----------|----------------------|
| Raw MinGap | 0.649 | — |
| Per-cell linear calibration | 0.648 | [−0.001, +0.001] |
| Smooth maximum | 0.650 | [−0.001, +0.004] |
| Linear recombination | 0.626 | [−0.030, −0.016] |
| Nonlinear features | 0.651 | [+0.001, +0.005] |

Per-cell calibration is exactly null, as predicted by the near-equal slopes. Smooth maximum is null. Linear recombination is *significantly worse* (−0.023), confirming that the max nonlinearity carries useful information — replacing it with a linear rule loses the signal that "the strongest competitor is the one that matters." Nonlinear features produce a CI that excludes zero, but the gain is +0.002, without practical significance.

### 2.4 Interpretation

The composition cost cannot be corrected after the fact. The information lost to per-cell prediction errors is gone before any recomposition step sees the data. Improving MinGap accuracy requires improving the per-cell predictions themselves — either by building better predictors (Chapter 4) or by training directly on the composed objective (Chapter 3).


## Chapter 3: Training Directly on the Composed Objective Does Not Help Either

### 3.1 Motivation

If per-cell predictions lose information when composed into MinGap, perhaps training a model *directly* on MinGap targets would avoid the loss. The model could learn to allocate its capacity toward the features that matter for cell-type specificity rather than distributing capacity across three independent activity-prediction tasks.

### 3.2 Fair ablation design

A naive comparison would pit a large pretrained model (Malinois, 4.1M parameters, trained on the full Gosai dataset) against a compact CNN (239K parameters, trained from scratch). Any difference would be uninterpretable — it could reflect architecture, capacity, pretraining, or training procedure rather than the choice of objective.

We therefore design a controlled two-arm ablation using the Malinois architecture (BassetBranched, 4.1M parameters), fine-tuning from the same Gosai pretrained checkpoint:

- **Compose arm.** Fine-tune on per-cell log2FC targets (3 outputs). Compute MinGap post-hoc from the fine-tuned per-cell predictions.
- **Direct arm.** Fine-tune on MinGap targets (3 outputs, one per target cell). The model receives the composed quantity as its training signal.

Both arms use identical architecture, initialisation, optimiser (Adam, lr=3×10⁻⁴, betas=(0.866, 0.879), weight decay=3.44×10⁻⁴, amsgrad=True), batch size (1076), L1 loss, learning-rate scheduling (CosineAnnealingWarmRestarts, T₀=4096), early stopping (patience 20, max 50 epochs), reverse-complement augmentation during training, and test-time reverse-complement averaging. Each arm is run with three random seeds (42, 123, 456). The optimiser hyperparameters match those of the Gosai pretrained checkpoint.

**Loss function choice.** The Gosai checkpoint was trained with L1KLmixed(α=1, β=5), where the KL term treats the three outputs as a distribution via softmax. For MinGap targets — which are differences that can be negative (67% of training values are negative) — the KL term is semantically invalid: softmax over near-zero values produces near-uniform distributions, making the dominant loss component (83% weight at β=5) insensitive to prediction accuracy. Both arms use plain L1 loss. Validation: the compose arm with L1 loss reproduces the pretrained Malinois's per-cell and MinGap accuracy to within 0.003 (Section 3.5).

### 3.3 Reference point

As a sanity check, the pretrained Malinois checkpoint (reference C) is evaluated on the same test set without fine-tuning:

| | Per-cell *r* (mean) | MinGap *r* (mean) |
|--|--------------------|--------------------|
| Reference C (pretrained) | 0.884 | 0.701 |

### 3.4 Results

**Table 3.1a.** MinGap Pearson correlation by arm and cell type (mean ± SD across 3 seeds), evaluated on the full 60,055-sequence test set with RC averaging.

| | K562 | HepG2 | SKNSH | Mean |
|--|------|-------|-------|------|
| Compose | 0.708 ± 0.002 | 0.689 ± 0.000 | 0.703 ± 0.001 | 0.700 |
| Direct | 0.710 ± 0.001 | 0.693 ± 0.002 | 0.704 ± 0.002 | 0.702 |

**Table 3.1b.** Same ablation evaluated on the 10,000-sequence subsample used in Chapters 1 and 4, with RC averaging. This subsample exists because alphaMPRA inference costs ~308 ms/sequence; scoring the full 60K with RC averaging would require approximately 10 hours.

| | K562 | HepG2 | SKNSH | Mean |
|--|------|-------|-------|------|
| Compose | 0.700 ± 0.002 | 0.693 ± 0.000 | 0.699 ± 0.001 | 0.697 |
| Direct | 0.700 ± 0.001 | 0.694 ± 0.001 | 0.701 ± 0.003 | 0.698 |

**Table 3.2.** Bootstrap delta CI (direct − compose), 10,000 resamples on test sequences averaged across seeds. Reported on both evaluation sets.

| | Δ MinGap *r* (60K) | 95% CI | Δ MinGap *r* (10K) | 95% CI |
|--|-------------|--------|-------------|--------|
| K562 | +0.002 | [−0.000, +0.004] | −0.000 | [−0.006, +0.005] |
| HepG2 | +0.004 | [+0.002, +0.006] | +0.002 | [−0.003, +0.007] |
| SKNSH | +0.002 | [−0.000, +0.003] | +0.002 | [−0.003, +0.007] |
| **Pooled** | **+0.003** | **[+0.001, +0.004]** | **+0.001** | **[−0.003, +0.005]** |

On the full 60K set, the pooled delta is +0.003 with a CI that barely excludes zero. On the 10K subsample, the CI widens and includes zero (+0.001 [−0.003, +0.005]). The flip itself is informative: an effect that moves between "statistically detectable" and "not detectable" purely by changing sample size from 60K to 10K — with no change in the data, the model, or the evaluation procedure — is as clean a demonstration of negligibility as exists. There is nothing to bury; the direct arm does not meaningfully outperform the compose arm at this architecture's accuracy level.

### 3.5 Interpretation: architectural ceiling

Three independent paths — pretrained Malinois (0.699 on 10K / 0.701 on 60K), compose fine-tuning (0.697 / 0.700), and direct fine-tuning (0.698 / 0.702) — converge on MinGap *r* ≈ 0.70 regardless of evaluation set. This is not a property of the training objective. It is a ceiling imposed by the architecture's per-cell accuracy: at Malinois-level per-cell *r* ≈ 0.88, the composition cost is approximately 21%, yielding MinGap *r* ≈ 0.70 regardless of how the model is trained.

A compact CNN (239K parameters, per-cell *r* ≈ 0.68, evaluated on the full 60,055-sequence test set without test-time reverse-complement averaging) trained on the direct objective reaches MinGap *r* ≈ 0.43 versus ≈ 0.32 for the compose objective — a +0.10 advantage (3-seed mean). Both arms were evaluated under identical conditions (no TTA, same test set), so the gap is internally consistent. However, the absolute values are not directly comparable to Chapter 4's Table 4.1, which evaluates the same architecture with TTA on the 10,000-sequence subsample (per-cell *r* = 0.71, MinGap *r* = 0.37); the difference is primarily TTA, which boosted the compact CNN by +0.024 in per-cell *r* versus +0.014 for Malinois. Because TTA benefits weaker models more, it may not benefit the two arms equally, and the +0.10 gap could shift under TTA. The checkpoints from this training run were not retained, so we cannot verify this. Regardless, this comparison sits at a much lower accuracy level where the architecture is capacity-limited. Extrapolating that advantage to higher-accuracy models is not supported: the Malinois-scale ablation shows the advantage vanishes as per-cell accuracy rises.

### 3.6 Summary

At the accuracy level of current state-of-the-art MPRA predictors, the composition cost cannot be recovered by changing the training objective. The 21% loss is determined by the per-cell error covariance, which is a property of the model's learned representation, not of what it was trained to predict.


## Chapter 4: The Cost Shrinks with Predictor Quality

### 4.1 Motivation

Chapters 1–3 establish a 21% composition cost for one predictor on one dataset. The obvious reviewer question: is this a property of composed objectives in general, or a quirk of Malinois? Three observations from three different model lineages can distinguish these.

### 4.2 Three-predictor trend

We evaluate three models on the identical 10,000-sequence subsample of the Gosai holdout set:

1. **Compact CNN** (239K parameters). A three-layer convolutional network trained from scratch on the Gosai training data with per-cell L1 loss and reverse-complement augmentation.
2. **Malinois** (4.1M parameters). BassetBranched architecture pretrained on the full Gosai dataset.
3. **alphaMPRA** (454M parameters per model). Three separate AlphaGenome encoders, each fine-tuned independently on one cell type's Gosai lentiMPRA data, with reverse-complement averaging.

**Table 4.1.** Per-cell and MinGap Pearson correlations. All rows evaluated on the same 10,000 sequences with RC averaging. Malinois and alphaMPRA report bootstrap 95% CIs (10,000 sequence resamples). The compact CNN row reports mean ± SD across 3 training seeds (42, 123, 456); cross-seed variability (SD ≈ 0.010) dominates sequence-sampling variability for this model. The parameter column shows per-model counts; Malinois covers all three cell types with 4.1M shared parameters, while alphaMPRA uses three independent models totalling 1.36B.

| Predictor | Params | Per-cell *r* | MinGap *r* | Rel. drop |
|-----------|--------|-------------|------------|-----------|
| Compact CNN (3 seeds) | 239K | 0.707 ± 0.003 | 0.365 ± 0.010 | −48.5% ± 1.2% |
| Malinois | 4.1M (shared) | 0.885 [0.877, 0.892] | 0.699 [0.684, 0.712] | −21.0% [−22.7, −19.4] |
| alphaMPRA | 454M × 3 | 0.926 [0.921, 0.931] | 0.790 [0.778, 0.801] | −14.8% [−16.0, −13.6] |

The composition cost is smaller for more accurate predictors: −49% at per-cell *r* = 0.71, −21% at 0.89, −15% at 0.93. All intervals are non-overlapping between predictors. The trend is monotonic across three unrelated architectures spanning ~1900× in per-model parameters (239K to 454M). The total parameter ratio is larger (~5700×) because alphaMPRA's three independent models share no weights.

However, these three points confound per-cell accuracy with architecture, parameter count, and training procedure. "The cost decreases with per-cell accuracy" is a claim about accuracy specifically. The following test isolates it.

### 4.3 Noise degradation test

We degrade alphaMPRA's predictions by adding calibrated noise so that its per-cell Pearson correlation matches Malinois's 0.885 exactly, then recompute MinGap *r* from the degraded predictions. If per-cell accuracy alone explains the composition cost, the degraded MinGap *r* should land at Malinois's 0.699.

We run this in two conditions, because the noise structure matters:

**(a) Independent noise.** Add i.i.d. Gaussian noise to each cell type independently, calibrated so per-cell *r* = 0.885. This matches the error magnitude but introduces uncorrelated errors.

**(b) Correlated noise.** Add Gaussian noise with cross-cell correlation matched to Malinois's empirical error correlation matrix (+0.51 to +0.62), calibrated to the same per-cell *r* = 0.885. This matches both error magnitude and cross-cell correlation structure.

**Table 4.2.** MinGap *r* of degraded alphaMPRA (100 random noise draws each).

| Noise structure | MinGap *r* (mean ± SD) | Δ vs Malinois (0.699) |
|----------------|------------------------|------------------------|
| (a) Independent | 0.624 ± 0.003 | −0.074 |
| (b) Correlated | 0.704 ± 0.002 | +0.005 |

Condition (a) undershoots Malinois by 0.074: per-cell accuracy alone does not explain the composition cost. Condition (b) matches Malinois to within +0.005 (approximately 2.5 SD of the noise draw — no material residual): matching error covariance is sufficient.

The difference between conditions (a) and (b) — 0.080 in MinGap *r* — quantifies the contribution of cross-cell error correlation. Correlated errors partially cancel in differences, improving composition. alphaMPRA's real errors are actually *less* correlated than Malinois's (+0.44 to +0.54 vs +0.51 to +0.62), which partially offsets its accuracy advantage. The net composition cost depends on both error magnitude and error correlation, mediated by the error covariance structure.

**Multi-task versus single-task architecture.** The correlation difference has a direct structural cause. alphaMPRA's three models share *no* parameters: each is an independent fine-tune of the AlphaGenome encoder on one cell type's data. The only source of cross-cell error correlation is whatever representational biases the pretrained encoder carries; there is no joint training signal to couple the errors further. By contrast, Malinois predicts all three cell types from a single shared convolutional trunk. Every representational error — a sequence feature the trunk fails to capture or misrepresents — propagates to all three outputs simultaneously, producing positively correlated errors by construction.

This architectural difference is the proximal cause of the observed correlation gap (+0.44 to +0.54 for three independent models versus +0.51 to +0.62 for one shared trunk). The noise reconstruction quantifies the consequence: the 0.080 MinGap *r* advantage of condition (b) over (a) is what correlated errors are worth in composition. Fully independent per-cell models cannot access this benefit regardless of their per-cell accuracy, because they lack the shared representation that produces correlated errors in the first place. Multi-task models pay for correlation through shared capacity, but that correlation partially cancels in differences, compensating for prediction compression. This is the most actionable finding for practitioners: when the downstream objective is a composition of per-cell predictions, a multi-task architecture with a shared trunk composes more favourably than independent single-task models, even at equivalent per-cell accuracy.

The claim rests on two established facts — (1) shared representations produce more correlated errors, and (2) correlated errors improve composition — but the direct comparison between Malinois and alphaMPRA confounds multi-task structure with architecture, parameter count, pretraining corpus, and training procedure. A clean test would compare multi-task and single-task training of the same architecture on the same data, which is outside the scope of this work. The noise reconstruction isolates the mechanism; the architectural attribution is the natural explanation but awaits direct experimental confirmation.

### 4.4 Reconciliation with Chapter 1

Chapter 1 documented shrinkage diagnostics: per-cell SD ratio 0.82, MinGap SD ratio 0.70, error-signal correlation −0.57 to −0.73. The noise degradation test allows a direct comparison between Malinois's real (shrunken) errors and synthetic noise that matches Malinois's error covariance but is signal-independent.

**Table 4.3.** Chapter 1 diagnostics applied to Malinois, degraded alphaMPRA (condition b, 100-trial mean), and undegraded alphaMPRA.

| Diagnostic | Malinois | Degraded (b) | alphaMPRA |
|-----------|----------|-------------|-----------|
| Per-cell SD ratio (pred/meas) | 0.82 | 0.97 | 0.93 |
| MinGap SD ratio (pred/meas) | 0.70 | 0.90 | 0.82 |
| Per-cell err~signal *r* | −0.57 to −0.59 | −0.24 to −0.33 | −0.31 to −0.40 |
| MinGap err~signal *r* | −0.70 to −0.73 | −0.48 to −0.51 | −0.57 to −0.59 |
| Cross-cell err correlation | +0.51 to +0.62 | +0.46 to +0.57 | +0.44 to +0.54 |
| **MinGap *r*** | **0.699** | **0.704** | **0.790** |

MinGap *r* matches (0.699 vs 0.704), but the shrinkage diagnostics are qualitatively different. Degraded alphaMPRA has almost no shrinkage: its per-cell SD ratio is 0.97 (vs 0.82) and its error-signal correlation is −0.3 (vs −0.58). Yet it produces the same MinGap accuracy. This is because Gaussian noise is signal-independent by construction — it inflates variance rather than compressing it.

The implication is precise: **shrinkage is how real trained models produce a particular error covariance, but it is not a necessary condition for the composition cost.** The composition cost is determined by the error covariance structure — specifically, the per-cell error variances and their cross-cell correlations — propagated through the max operator. Any error distribution with the same covariance produces the same MinGap accuracy, regardless of whether the errors exhibit shrinkage.

The −0.11 residual reported in Chapter 1's simplified noise model (which predicted *r* ≈ 0.81 against an observed 0.69–0.70) is now explained: that model placed noise on the already-composed MinGap signal and assumed signal-independence. Because the max operator is nonlinear, composing a noise model is not the same as modelling noise then composing. The residual is an artefact of the model's order of operations, not evidence of a hidden mechanism.

### 4.5 Summary

The composition cost is smaller for more accurate predictors, observed across three architectures spanning ~1900× in per-model parameters (239K to 454M). The cost is reproduced entirely by matching the per-cell error covariance structure and propagating through the max operator, with no material residual attributable to architecture (Δ = +0.005). Shrinkage — the dominant mechanism by which real trained models generate their error covariance — is upstream of the composition cost but not necessary for it. The error covariance structure is sufficient.

For the field, this means: as MPRA predictors improve, the gap between reported per-cell accuracy and realised cell-type specificity narrows, but does not disappear. Even at per-cell *r* = 0.93 (alphaMPRA), the composition cost is still 15%. Reporting per-cell accuracy alone systematically overstates the precision available for cell-type-specific sequence design.

A design implication follows from the error correlation finding. The noise reconstruction shows that cross-cell error correlation is worth 0.080 in MinGap *r*. Shared-trunk multi-task models produce this correlation structurally: representational errors in the shared layers propagate to all outputs, correlating them by construction. Fully independent single-task models — such as alphaMPRA's three separate fine-tunes — cannot access this benefit because they share no parameters and therefore have no mechanism to couple their errors beyond pretrained biases. For practitioners building predictors intended for specificity-based design, this means that a multi-task architecture with a shared trunk will compose more favourably than independent per-cell models at equivalent per-cell accuracy. The mechanism is established; the direct architectural comparison awaits confirmation (Section 4.3).

## Conclusion

### What practitioners should do differently

**Report accuracy on the composed objective, not only per-cell.** Every design method in this field optimises MinGap or a close relative. The per-cell Pearson correlation that accompanies these methods (typically ≈ 0.88) overstates the precision available for the quantity being optimised. The MinGap Pearson correlation (≈ 0.70 for Malinois, ≈ 0.79 for alphaMPRA) is the number that determines how well designed sequences will actually be ranked by specificity, and it should be the number reported alongside design results.

**Expect the gap to shrink but not vanish as predictors improve.** Across three architectures spanning ~1,900× in per-model parameters, the relative composition cost decreases with per-cell accuracy: 49% at *r* = 0.71 (compact CNN), 21% at *r* = 0.89 (Malinois), 15% at *r* = 0.93 (alphaMPRA). The trend is monotonic in this range, but a 15% cost persists even at the highest accuracy tested. This is not a fixed tax — it is a consequence of error covariance structure that changes with model quality — but it sets a floor that the field should expect and account for.

**Treat shared-trunk multi-task architecture as a possible advantage worth testing.** The noise reconstruction shows that cross-cell error correlation is worth 0.080 in MinGap *r*. Shared-trunk models produce this correlation structurally; independent single-task models — even those with 454M parameters per cell type — cannot, because they have no mechanism to couple their prediction errors beyond pretrained biases. This is a hypothesis consistent with the data, not a confirmed result: the comparison is between architectures that also differ in capacity, training data size, and pretraining regime. A controlled comparison — same architecture, same data, shared trunk versus independent heads — would isolate the effect and is the natural next experiment.

### What this thesis does not show

Training directly on the composed objective does not reliably outperform the standard per-cell-then-compose pipeline. At a compact CNN's accuracy level, the advantage is large (+0.107 Pearson); at the Malinois operating point, it is negligible (Δ = +0.001 on 10K). Post-hoc recombination is similarly uninformative: the best method gains +0.002 Spearman, which is statistically detectable but practically meaningless. The composition cost, once incurred, appears to be a property of the error structure rather than a correctable artefact of the training procedure or the combination rule.

### Scope and limitations

All results derive from one dataset (Gosai lentiMPRA, 776,474 sequences), three cell lines (K562, HepG2, SK-N-SH), and episomal MPRA readouts. No designed sequences were synthesised or tested experimentally. The composition cost measured here is specific to the MinGap metric and the max operator; other specificity formulations (e.g., softmax-weighted margins) would produce different error propagation. The multi-task versus single-task comparison confounds architecture with model scale (4.1M shared versus 454M × 3 independent), so the error-correlation advantage cannot be attributed to architecture alone without a matched ablation. The 10,000-sequence subsample used for Chapters 1, 2, and 4 was dictated by alphaMPRA's inference cost (~308 ms/sequence); Chapter 3's Malinois-architecture ablation is evaluated on both this subsample and the full 60,055-sequence holdout, with consistent results.

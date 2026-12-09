# Pre-registration — Phase 11: effect sizes, equivalence, calibration, error analysis

Written and committed **before any Phase 11 statistic is computed** (2026-12-09). The commit hash of this file is
recorded in the Phase 11 report. Any analysis added after Phase 11 results are seen is labelled *exploratory*.

**Disclosure.** This is not a blind analysis. The Phase 9 results (`d1b_summary.csv`, `stats_ttest_d1b.csv`,
`stats_bootstrap_d1b.csv`, `d3b_noise.csv`, `phase9_decision.json`) were already known when this file was written.
Phase 11 trains no model and changes no prediction. It only reads the existing out-of-fold predictions of the 1080
Phase 9 runs (6 methods × 2 arms × 2 protocols × 15 split-folds × 3 seeds) and their `log.csv` files. The Phase 9
decision (scenario C) is final and is not re-evaluated here.

## 1. Inputs (unchanged)
- Methods: Connectogram (v2), NVG, HVG, RP, STFT+ResNet18, 1D-ResNet. Arms: `fixed`, `lr_tuned`. Protocols: P3, P2.
- Per run: `oof_pred.csv` (clean test fold) and `d3b_pred.csv` (clean + AWGN 30/20/10 dB, 5 realizations).
- Near-duplicate groups: `bonn/qc/groups.csv` (5 groups with more than one member, 11 segments in total). Splits keep
  each group inside one fold; this is asserted again.
- Aggregation (as Phase 9): metric per run → mean over the 3 seeds per split-fold → mean ± SD over 15 split-folds.

## 2. Analysis families and endpoints
**Primary:** P3, `lr_tuned`, macro-F1. **Secondary:** accuracy, ictal recall, balanced accuracy, κ, P2 ROC-AUC; P2;
`fixed` arm. Each (arm × protocol × metric) cell is its own family of 15 method pairs.

### 2.1 Effect sizes and confidence intervals (all 15 pairs)
- Effect size = mean difference of the metric between two methods (A − B), seed-averaged, over 15 split-folds.
- **Grouped paired bootstrap 95 % CI**: within each split-fold, resample the near-duplicate groups (clusters) of the
  test fold with replacement (singletons are their own group); the same resample is used for all methods and all
  seeds; metric per seed → seed mean → mean over 15 split-folds; percentile interval; B = 10 000; RNG
  `numpy.random.default_rng([11, arm_index, protocol_index])` with arm index fixed↔0, lr_tuned↔1 and P3↔0, P2↔1.
- **Nadeau–Bengio corrected t-test** on the 15 seed-averaged split-fold differences (ratio n_test/n_train as in
  Phase 9), Holm over the 15 pairs, and the corrected 95 % CI: d̄ ± t₀.₉₇₅,₁₄ · √((1/15 + ratio) · s²).
- The two intervals are shown side by side. The Phase 9 (ungrouped) bootstrap CI remains the pre-registered interval
  of the Phase 9 decision; the grouped CI is a sensitivity analysis.
- Wording rule: a pair with Holm p ≥ 0.05 is called "not significantly different", never "equivalent", unless 2.2
  is met.

### 2.2 Equivalence (TOST)
- Margin ±0.02 macro-F1 (the margin of the Phase 9 COMPETITIVE rule).
- Test: two one-sided Nadeau–Bengio corrected t-tests, H₀: d ≤ −0.02 and H₀: d ≥ +0.02, df = 14;
  p_TOST = max of the two one-sided p-values. Holm over the 15 pairs.
- A pair is called **equivalent within ±0.02** only if Holm-adjusted p_TOST < 0.05. As a secondary check, the grouped
  bootstrap 90 % CI is reported and should lie inside [−0.02, 0.02].
- Applies to the primary cell (P3, `lr_tuned`, macro-F1). Other cells are reported as secondary.

### 2.3 Calibration (descriptive)
- Per run, from the class probabilities: multiclass **Brier score** (mean over segments of Σ_c (p_c − y_c)²) and
  **ECE** with 15 equal-width bins on the top-class confidence (weighted |accuracy − confidence|).
- Conditions: clean (= OOF) and 30/20/10 dB (each realization scored separately, then averaged over the 5
  realizations within a run).
- Summary: mean ± SD over 15 split-folds of the seed-averaged values, per arm × protocol × method × condition.
- **Reliability diagram**: P3, `lr_tuned`, clean, 20 dB and 10 dB; predictions pooled over all 45 runs per method
  (and the 5 realizations under noise); 15 equal-width bins; bins with fewer than 10 predictions are not drawn.
- No hypothesis test on calibration. Note in the text: models were trained with class-weighted CE and without
  post-hoc calibration, which affects probability calibration.

### 2.4 Error analysis (descriptive; `lr_tuned`; P3 primary, P2 reported)
Each segment is predicted 9 times per method (3 repetitions × 3 seeds). Segment error rate = wrong / 9.
1. **Error by set** (Z, O, N, F, S): pooled error rate of all predictions per set and method; clean and 10 dB.
2. **Missed ictal segments**: S segments with error rate ≥ 0.5 per method ("consistently missed"); list and the
   number of methods that share each one.
3. **Error overlap between methods**: per run (same rep, fold, seed), Jaccard index of the sets of misclassified
   segments for each method pair, averaged over the 45 runs; and the segment-level Jaccard of the "consistently
   misclassified" sets (error rate ≥ 0.5). Descriptive oracle accuracy of each pair (at least one correct) as an
   upper bound of ensemble potential; no ensemble is trained or claimed.
4. **Near-duplicate segments**: error rate of the 11 segments in multi-member groups versus the other segments of
   the same classes, per method. Descriptive only (n = 11).
5. **Shift towards Healthy at 10 dB** (P3): for each true set, the share of predictions in each class at clean, 20 and
   10 dB (pooled over runs and realizations).

### 2.5 Learning curves (descriptive)
- From `log.csv` of the `lr_tuned` runs: train loss, internal-validation loss and validation macro-F1 per epoch.
- Per method: median and IQR across runs at each epoch, computed over runs still active at that epoch; the number of
  active runs is shown. P3 main figure, P2 supplementary.

## 3. Outputs
`docs/results/stats_bootstrap_d1c.csv` (pairs and per-method CIs, all metrics), `stats_effects_d1c.csv`
(bootstrap + Nadeau–Bengio side by side), `stats_tost_d1c.csv`, `calibration.csv`, `error_by_set.csv`,
`error_missed_ictal.csv`, `error_overlap.csv`, `error_neardup.csv`, `error_shift_10db.csv`,
`learning_curves.csv`; figures `docs/figures/{reliability, learning_curves, error_by_set}.{png,pdf}`.

## 4. Reproducibility and stopping
- All numbers come from scripts; none is typed by hand. Bootstrap seeds are fixed and a re-run must reproduce the
  files bit for bit (checked by running the script twice).
- Sanity checks (assertions): the ungrouped point estimates equal `d1b_summary.csv`; the Nadeau–Bengio values for
  macro-F1, accuracy, ictal recall and AUC equal `stats_ttest_d1b.csv`; the clean rows of `d3b_pred.csv` equal
  `oof_pred.csv`; no near-duplicate group crosses a train/test boundary.
- If an assertion fails, stop and report; do not adjust.

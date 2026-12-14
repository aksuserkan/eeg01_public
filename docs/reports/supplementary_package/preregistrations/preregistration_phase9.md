# Pre-registration — Phase 9: strong baselines and the "why a representation?" decision gate

Written and committed **before any baseline or Connectogram v2 model is trained** (2026-12-07). The commit hash of
this file is recorded in the Phase 9 report. Any change made after results are seen is labelled *exploratory*.

## 1. Fixed elements (unchanged from Phases 1–8)
- Data: Bonn Z/O/N/F/S, 4096 samples, 0.5–85 Hz zero-phase Butterworth (order 4), per sample.
- Frozen grouped splits `splits/{P3,P2}/rep{r}_fold{k}.json`, r ∈ {0,1,2}, 5 outer folds, 15 % internal validation.
- Weighted CE (weights from the training fold only), no augmentation, AdamW (wd 1e-4), cosine + 1-epoch warm-up,
  batch 32, ≤ 60 epochs, early stopping patience 10 on internal-val macro-F1, AMP, deterministic mode, dropout 0.25.
- D3 noise generator, seeds and the 5 realizations of Phase 5 (AWGN on the raw signal, test segments only).
- Existing D1–D3 result files are not overwritten; Phase 9 writes `d1b_*`, `d2b_*`, `d3b_*`.

## 2. Methods (6)
| Name | Input | Network |
|---|---|---|
| Connectogram (**v2**) | 224×224×3 image | ResNet18, ImageNet, full fine-tune |
| NVG, HVG, RP | 224×224×3 image (unchanged) | same |
| **B1 STFT** | 224×224×3 image | same |
| **B2 1D-ResNet** | 4096-sample signal, per-sample z-score | 1D ResNet18 analogue, from scratch |

- **Connectogram v2** (decision §0(a)): exactly equal to the authors' `gGram` code (500/500 segments bit-identical,
  `prev` view semantics). v1 (copied `prev`) results are archived as `connectogram_v1`.
- **B1 STFT** (a priori, not tuned): periodic Hann window 256 samples (≈1.47 s), hop 32, no padding (121 frames),
  |rFFT| in dB with floor 1e-10·peak, bins 0–85 Hz (126 bins), per-sample min-max to [0,1], low frequency at the
  bottom, area resize to 224×224, copied to 3 channels. Tuning of STFT parameters is deferred to Phase 13 with the same
  budget as the representations.
- **B2 1D-ResNet**: stem Conv1d(k7, s2, 64) + BN + ReLU + MaxPool(k3, s2); BasicBlock1d stages [2,2,2,2], widths
  64/128/256/512, strides 1/2/2/2, kernel 3; global average pooling; Dropout 0.25; Linear. ≈3.85 M parameters
  (ResNet18 image: ≈11.2 M). No pre-training (this difference is stated in the paper).
- Reference: amplitude logistic regression (existing) stays as a shortcut reference in tables; it is not part of the
  decision rule.

## 3. Tuning budget, seeds, arms
- Same lr grid for all six methods: {1e-4, 3e-4, 1e-3}. Nothing else is tuned.
- Training seeds: t ∈ {0,1,2}, seed = 42 + r + 100·t (t = 0 equals the Phase 4 seed). Run directory
  `runs/{P}/{method}[_lr{lr}]/rep{r}_fold{k}[_t{t}]/` (suffix omitted for lr = 1e-4 / t = 0). Phase 4 runs of
  NVG/HVG/RP at lr = 1e-4, t = 0 are reused unchanged.
- **lr selection** per (protocol, method, rep, fold, t) from internal validation only: max val macro-F1; ties →
  min weighted val CE (at the best epoch); remaining ties → smallest lr. For reused Phase 4 runs the val CE is
  recomputed from `best.pt` on the val split only. `lr_selection.json` is written and hashed **before** test
  predictions of new runs are made; each run records that hash.
- Arms: `fixed` (lr = 1e-4, Phase 4 protocol) and `lr_tuned` (**primary**).
- Total: 6 × 2 protocols × 3 lr × 15 split-folds × 3 seeds = 1620 runs (90 reused).

## 4. Endpoints and statistics
- Primary endpoint: **P3 macro-F1, `lr_tuned` arm.** Secondary: accuracy, ictal recall, balanced accuracy, κ,
  P2 AUC; `fixed` arm; P2.
- Aggregation: per split-fold (r,k), average over the 3 training seeds; then mean ± SD over the 15 split-folds.
  Variance components (one-way random effects, split-fold as group): σ²_seed = MS_within, σ²_split =
  max(0, (MS_between − MS_within)/3).
- Pairwise tests: all 15 method pairs, Nadeau–Bengio corrected repeated k-fold t-test on the 15 seed-averaged
  split-fold values (ratio n_test/n_train as in Phase 6), Holm over the 15 pairs (α = 0.05), per protocol × arm.
- Paired bootstrap 95 % CI of the mean macro-F1 difference: segment unit, B = 10 000, resampling test segments with
  replacement within each split-fold (same indices for both methods and all seeds), macro-F1 per seed → seed mean →
  mean over 15 split-folds; percentile interval; RNG seed 0.
- "Not significant" is never written as "equivalent".

## 5. Decision rule (primary: P3, `lr_tuned`, macro-F1)
Definitions: *best representation* R* = the representation (Connectogram, NVG, HVG, RP) with the highest mean;
*best baseline* B* = the better of STFT and 1D-ResNet; Δ = F1(R*) − F1(B*); p = Holm-adjusted p of the (R*, B*)
pair; CI = bootstrap 95 % CI of Δ.

Clean outcome:
- **REP_SUPERIOR**: p < 0.05 and Δ > 0.
- **COMPETITIVE**: p ≥ 0.05 and CI ⊂ [−0.02, +0.02].
- **BASELINE_SUPERIOR**: p < 0.05 and Δ < 0.
- **INCONCLUSIVE**: p ≥ 0.05 and CI not inside [−0.02, +0.02].

Other axes (evaluated for every outcome, reported always):
- **Noise axis**: a representation R has a noise advantage if at 20 dB or at 10 dB its macro-F1 (seed- and
  realization-averaged per split-fold) is higher than **both** baselines with Holm-adjusted p < 0.05 (Nadeau–Bengio;
  family = 4 representations × 2 baselines × 2 SNR = 16 tests).
- **Cost axis**: R has a cost advantage if its end-to-end inference time (preprocessed signal → prediction,
  batch = 1, median of 100 after 10 warm-up) is ≤ 0.5× that of **both** baselines on single-core CPU or on GPU,
  with non-overlapping IQRs.

Scenario:
- **A — competitive**: clean outcome COMPETITIVE (or REP_SUPERIOR, reported as A+ "representation superior").
- **B — behind/inconclusive on accuracy, ahead on another axis**: clean outcome BASELINE_SUPERIOR or INCONCLUSIVE,
  and at least one representation has a noise or cost advantage. Title and abstract state plainly that baselines are
  better (or not distinguishable) on clean data.
- **C — no advantage on any axis**: clean outcome BASELINE_SUPERIOR or INCONCLUSIVE and no noise/cost advantage.
  Options are put to the user: (i) merge with another manuscript, (ii) lower target/claim, (iii) search another axis in Phases
  12–15 (any hypothesis formed after seeing these results is exploratory).
- INCONCLUSIVE is reported as such inside B or C (no claim of equivalence or of inferiority).

## 6. Stopping rules
1D-ResNet collapse, NaN, or val macro-F1 persistently < 0.33 → stop and report. No architecture change based on test
data. If the measured time estimate exceeds 6 h, ask before continuing.

> *Edited 2026-12-11 after the fact: one reference to an internal path or project was replaced; nothing else changed. The registered text is in commit `b70d0c4`.*

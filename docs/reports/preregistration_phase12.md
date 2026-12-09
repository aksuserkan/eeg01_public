# Pre-registration — Phase 12: coloured noise and artifact-like perturbations (D3c)

Written and committed **before any Phase 12 perturbed prediction is made** (2026-12-09). The commit hash of this file
is recorded in the Phase 12 report. Any analysis added after Phase 12 results are seen is labelled *exploratory*.

**Disclosure.** This is not a blind analysis. Phase 9 (D3b, white Gaussian noise) and Phase 11 (calibration and
error shift under AWGN) results were known when this file was written; the hypothesis that a graph/recurrence
representation could be more robust than the baselines under some noise type was formed after seeing them (Phase 9
report, user decision (iii)). Therefore:
- the analysis below is **pre-specified** (types, levels, seeds, tests, families and decision rule are fixed here),
- but any noise-axis advantage it finds is reported as **pre-registered, hypothesis-generating** evidence. It does
  not change the Phase 9 decision (scenario C is final) and is not presented as confirmatory proof of superiority.
- Anything not listed here (other levels, other segments, other subgroups, other metrics as decision criteria) is
  *exploratory*.

## 1. Models and inputs (unchanged, no retraining)
- Frozen checkpoints of the Phase 9 run grid: Connectogram (v2), NVG, HVG, RP, STFT+ResNet18, 1D-ResNet;
  arms `fixed` and `lr_tuned`; protocols P3 and P2; 15 split-folds (3 repetitions × 5 folds) × 3 training seeds.
  The 4 representation checkpoints at lr = 1e-4, t = 0 are the D1 checkpoints (reused by Phase 9). Unique run
  directories are evaluated once (as D3b).
- Noise is added **only to test segments** of the evaluated fold, to the **raw cropped signal** (4096 samples),
  then the unchanged chain is applied: 0.5–85 Hz zero-phase band-pass → representation (or per-segment z-score for
  1D-ResNet) → frozen model. Images are never perturbed directly.
- Assertions per run: noisy seg_ids ⊆ that fold's test list and disjoint from its train/val lists; the clean
  condition reproduces the Phase 9 `oof_pred.csv` (labels identical and metrics identical; max |Δprob| reported, as
  in Phase 5/9 where float32/CSV rounding gave ≤ 3e-8).

## 2. Perturbation types (synthetic; named "-like" in the paper, not presented as physiological artifacts)
fs = 173.61 Hz, n = 4096 samples. Every perturbation n is generated unscaled, then scaled on its realised samples.
1. **pink** — 1/f power spectrum (α = 1): rFFT of white Gaussian noise multiplied by f^(−α/2), DC bin set to 0,
   inverse FFT, sample mean removed.
2. **powerline** — 50 Hz mains interference: sin(2π·50·t + φ), φ ~ U(0, 2π). 50 Hz < Nyquist (86.8 Hz); the
   largest rFFT bin of the perturbation is checked to be within one bin (fs/4096 ≈ 0.042 Hz) of 50 Hz. Harmonics
   (100 Hz, would alias) are not added. The 0.5–85 Hz band-pass does not remove 50 Hz (no notch filter in the
   protocol).
3. **emg_like** — white Gaussian noise band-passed 20–80 Hz (Butterworth order 4, zero-phase), multiplied by an
   amplitude envelope of bursts: number of bursts = max(1, Poisson(0.2 Hz × 23.6 s)), duration ~ U(0.25, 1.0) s,
   start ~ uniform, Tukey(0.5) taper, overlapping bursts take the maximum.
4. **eog_like** — low-frequency transients below 4 Hz: number of events = max(1, Poisson(0.25 Hz × 23.6 s)),
   monophasic positive Hann pulses of duration ~ U(0.3, 1.0) s (pulses add), then low-pass filtered at 4 Hz
   (Butterworth order 4, zero-phase) so that the spectrum is confined below 4 Hz. On intracranial recordings
   (sets N, F, S) EOG is physiologically implausible; this type only probes low-frequency transients.

The type parameters are chosen a priori (from the general artifact literature and the internal reference code),
not from any eeg02 test result, and are frozen in `src/eeg02/noise.py` (`TYPE_PARAMS`).

## 3. Severity, realizations, seeds
- **SNR definition (same as D3):** SNR_dB = 10·log10(P_x / P_n), P_x = mean(x²) of the raw cropped segment,
  P_n = mean(n²) of the realised perturbation. n is scaled so that this holds exactly on the realised samples;
  the measured SNR of every noisy segment is asserted to be within **±0.1 dB** of the target.
  (For bursty types this is a whole-segment ratio; the local SNR inside a burst is lower.)
- Levels: SNR ∈ {30, 20, 10} dB. Realizations s ∈ {0, …, 4}.
- **Seed** = first 4 bytes (little-endian) of sha256("{seg_id}|{type}") + s. The seed is independent of SNR, method,
  fold and model: for a given (segment, type, s) the same perturbation shape is used at all three SNR levels and by
  all six methods (common random numbers, paired design), as in D3.
- Descriptive diagnostic (not a decision criterion): the SNR after the 0.5–85 Hz band-pass,
  10·log10(mean(bp(x)²)/mean(bp(n)²)), per type and level (pink and eog_like lose part of their power to the
  0.5 Hz high-pass).
- The existing AWGN D3b results (Phase 9) are shown as a reference type in tables and figures; they are not
  re-computed or re-tested.

## 4. Cache and resumability
PNG cache `cache/{method}/{type}_snr{x}_s{s}/{seg_id}.png` for the 5 image methods (every segment in some test fold;
P2 test segments are a subset of P3's). 1D-ResNet inputs are regenerated on the fly from the same seeds. Per-run
predictions `runs/.../d3c_pred.csv`. Existing files are skipped. Disk use is estimated before generation.

## 5. Metrics
Per run × type × SNR × realization: macro-F1, ictal recall, accuracy, balanced accuracy, κ (P2: ROC-AUC),
multiclass Brier score and ECE (15 equal-width bins, top-class confidence; Phase 11 definitions).
Aggregation (as Phase 9/11): realizations averaged within a run → seeds averaged per split-fold → mean ± SD over the
15 split-folds. ΔF1 = F1(clean) − F1(noisy) per split-fold; **relative loss** = ΔF1 / F1(clean).

## 6. Statistics
- **Primary cell:** P3, `lr_tuned`, macro-F1. Secondary: ictal recall; P2; `fixed` arm (reported, same procedure).
- Per (arm × protocol × type × SNR) cell, on the 15 seed- and realization-averaged split-fold scores:
  Nadeau–Bengio corrected t-test (ratio n_test/n_train as Phase 9) and corrected 95 % CI.
- **Families (Holm within each family, per cell):**
  - **Family R — representation vs baseline:** 8 pairs (Connectogram, NVG, HVG, RP) × (STFT, 1D-ResNet).
  - **Family W — within groups:** 6 representation–representation pairs + STFT vs 1D-ResNet (7 pairs).
- Conservative sensitivity: Holm over all 96 Family-R tests of the primary arm × protocol (4 types × 3 SNR × 8).
- **Bootstrap CI:** grouped paired segment bootstrap (Phase 11 near-duplicate groups), B = 10 000, the same resample
  for all methods, seeds and realizations of a split-fold; percentile 95 % CI of the pair difference and of each
  method's mean. RNG `numpy.random.default_rng([12, arm_index, protocol_index, type_index, snr_index])`
  (fixed↔0, lr_tuned↔1; P3↔0, P2↔1; pink, powerline, emg_like, eog_like ↔ 0..3; 30, 20, 10 dB ↔ 0..2).
  As in Phase 11, the bootstrap CI reflects test-set sampling only and is not used as a significance test.
- Wording: Holm p ≥ 0.05 → "not significantly different", never "equivalent".

## 7. Decision rule (noise axis; same form as Phase 9)
For each type T (primary cell): a representation shows a **noise advantage under T** if, at 20 dB **or** 10 dB, it
beats **both** baselines in Family R with Holm p < 0.05 and a positive mean difference. The 30 dB level is reported
but not part of the rule. The result per type is reported together with the 96-test sensitivity correction. A
representation that meets the rule is reported as "pre-registered, hypothesis-generating" (see Disclosure).

## 8. Outputs
`docs/results/d3c_noise_runs.csv` (run × type × SNR × realization), `d3c_noise.csv` (split-fold level, seeds and
realizations averaged, ΔF1, relative loss), `d3c_noise_summary.csv`, `d3c_snr_check.csv` (measured SNR, post-filter
SNR, 50 Hz peak), `d3c_sanity.json`, `stats_ttest_d3c.csv` (NB + Holm, both families, + 96-test sensitivity),
`stats_bootstrap_d3c.csv`, `d3c_decision.json`.
Figures: `docs/figures/d3c_snr_f1_grid` (type × method SNR–F1 grid, P3 `lr_tuned`; P2 as `d3c_snr_f1_grid_p2`) and
`docs/figures/d3c_rep_grid` (type × representation images of one ictal segment). The segment is fixed a priori as
**S001** (first ictal segment in sorted order), SNR 10 dB, realization 0.

## 9. Stopping
If an assertion fails (test-only, SNR tolerance, clean = OOF), stop and report; do not adjust parameters after
seeing perturbed results.

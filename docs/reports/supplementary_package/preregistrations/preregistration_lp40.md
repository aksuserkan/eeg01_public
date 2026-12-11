# Pre-registration — 40 Hz low-pass control on Bonn (revision, Phase 16)

Written and committed before any model of this control is trained (2026-12-11). Approved by the user on 2026-12-11.

## 1. What was already known
All Bonn and CHB-MIT results, and one post hoc diagnostic: a logistic regression on seven relative band powers
(0.5-85 Hz) reached P3 macro-F1 0.946 and P2 0.969; limited to 0.5-40 Hz it fell to 0.865 and 0.888. The control is
motivated by that result. It is therefore a **post hoc, exploratory** control with a rule fixed in advance. It cannot
change the outcome of the primary comparison (`preregistration_phase9.md`).

## 2. Question
Does the advantage of the STFT baseline over the best image (Connectogram) on P3 depend on signal content above 40 Hz?
Band 40-85 Hz carries little power in EEG and may reflect the recording chain. The original Bonn study also used a
40 Hz low-pass filter.

## 3. Design
- The only change: band-pass 0.5-40 Hz instead of 0.5-85 Hz (same 4th-order zero-phase Butterworth), for training,
  validation and test segments. The filter attenuates and does not remove content above 40 Hz.
- STFT: only the bins up to 40 Hz are drawn (f_max = 40). Otherwise the per-sample min-max scaling in dB would be
  dominated by the filter's stop band. All other representation parameters are unchanged.
- Six methods x {P3, P2} x 15 frozen split-folds x 3 training seeds (42 + r + 100 t) = 540 runs; learning rate 1e-4;
  all other settings as in the `fixed` arm, which is the reference (0.5-85 Hz).
- Selection: early stopping on inner validation only. Nothing is tuned.

## 4. Analysis (macro-F1, seed-averaged per split-fold)
- **Primary:** gap = STFT - Connectogram on P3, at 85 Hz (`fixed` arm) and at 40 Hz, and the paired change of the gap
  (Nadeau-Bengio corrected t-test and 95 % CI).
  - **GAP_PERSISTS:** gap(40 Hz) >= 0.5 x gap(85 Hz).
  - **GAP_SHRINKS:** 0 < gap(40 Hz) < 0.5 x gap(85 Hz).
  - **GAP_REVERSES:** gap(40 Hz) <= 0.
  The category is descriptive; its uncertainty is given by the CI of the change.
- Secondary: change of each method (40 - 85 Hz), Holm over 6 per protocol; all 15 pairs at 40 Hz, Holm per protocol;
  whether any image exceeds both baselines; the same for P2; band-power logistic regression at both bands as reference.
- A non-significant difference is not described as equivalence. All results are reported whatever they are.

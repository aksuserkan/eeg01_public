# Pre-registration — Phase 15: CHB-MIT patient-independent evaluation

Written and committed **before any CHB-MIT signal is windowed, cached or seen by a model** (2026-12-10). User
decisions taken before this document (2026-12-10): channel **F7-T7**, window **4096 samples (23.6 s)**, **full**
scope (frozen arm with 3 seeds + tuned arm with a K = 7 validation search and a 3-seed final), **no** noise arm.

Purpose: CHB-MIT is **not** a performance validation. It tests whether the **ranking** of the six methods
(Connectogram, NVG, HVG, RP, STFT, 1D-ResNet) seen on Bonn is preserved under a patient-independent, imbalanced,
long-recording condition. Low performance is reported as is. No setting is tuned on test windows. If performance
is low or heterogeneous, the generalisation claim is narrowed, not the protocol changed.

## 1. Data
- PhysioNet CHB-MIT Scalp EEG Database v1.0.0 (ODC-By 1.0). Source: the existing read-only copy (856 files) at
  a local read-only directory, linked read-only as `data_root/chbmit/raw`. Every file's SHA-256 is
  recomputed and must equal both the official `SHA256SUMS.txt` and the stored manifest. No file is modified.
- Patient groups: chb21 = chb01 (same subject, PhysioNet description) → 23 groups (`P01`…`P24`, no `P21`); chb24
  has no SUBJECT-INFO row and is its own group (assumption, reported).
- Records: listed in their case summary, 256 Hz, carrying **F7-T7**. Excluded: chb12_27–29 (referential montage,
  no F7-T7), chb24 records absent from the summary. Seizure annotations: the summary file, reconciled with the WFDB
  `.seizures` file where present (intersection = seizure; union − intersection = `annotation_conflict`, excluded).

## 2. Signal chain (identical to Bonn after resampling)
1. Read F7-T7 (physical µV) of the whole record.
2. Polyphase resampling 256 → 173.6 Hz (`resample_poly`, up/down = 217/320; built-in anti-alias FIR). The 0.006 %
   difference to Bonn's 173.61 Hz is ignored; sample-based representation parameters keep their physical scale.
3. Windows of **4096 samples** (23.59 s) on a grid aligned to the record start, **hop 2048 samples** (½ window).
4. Per window, the Bonn preprocessing unchanged (`data.preprocess`: 0.5–85 Hz, Butterworth order 4, zero phase),
   then each representation's own per-window normalisation. No notch (Bonn has none); 60 Hz mains lies inside the
   pass band. It is reported descriptively and not removed. Phase 13's candidate c6 ("no filter") uses the raw
   resampled window.
5. Flat windows (> 50 % of consecutive differences exactly 0) are excluded.

## 3. Labels (window = unit; ictal vs non-ictal)
- **ictal (1)**: the window lies entirely inside one reconciled seizure of its record.
- **non-ictal (0)**: no overlap with [onset − 300 s, offset + 300 s] of any seizure of the case (neighbouring files
  included through the summary clock times; without clock time only the record's own seizures), and no overlap
  with a conflict interval ± 300 s.
- **boundary** (partial overlap with a seizure), **peri_ictal** (inside the 300 s buffer), **conflict**, **flat**:
  excluded from training, validation and window-level metrics. Boundary and peri-ictal windows of test groups **are
  predicted** and used for event-level scoring only (§7).

## 4. Splits (before windowing)
- Outer: 5 folds of patient groups, deterministic greedy balance on ictal seconds → groups → hours, seeded tie break
  (seed 42). Every group is tested exactly once. Frozen to `data_root/chbmit/splits/group5.csv` before windows exist.
- Inner validation: per fold, round(0.15 × n_train_groups) groups with ≥ 1 ictal window, seeded (42 + 1000 + fold);
  if fewer groups with ictal windows remain, the next ones in the permutation are taken.
- Asserts (every run): train / val / test patient groups, records, seizures and window hashes pairwise disjoint.
- LOPO is not run (scope).

## 5. Imbalance (train and val only)
- Per fold, all ictal windows of the role plus a seeded sample of non-ictal windows of total size **5 × n_ictal**,
  spread equally over the role's groups (capped by availability, remainder redistributed), seed 42 + fold for
  train and 42 + 500 + fold for val. The same subset is used by every method, arm and seed of that fold (paired).
- Class-weighted CE from the sampled train labels (Bonn rule). Test: natural distribution, all included windows.
- **Balanced test scenario** (separate, labelled): all ictal windows + an equal seeded (seed 42) non-ictal sample per
  test group, taken from the natural-distribution predictions (no extra inference).

## 6. Training (Bonn hyper-parameters, `configs/common.yaml`)
ResNet18 (ImageNet) for images, 1D-ResNet from scratch; AdamW wd 1e-4, cosine + 1 warm-up epoch, batch 32,
≤ 60 epochs, patience 10 on inner-val macro-F1, dropout 0.25, AMP, deterministic. Seeds t ∈ {0, 1, 2}:
42 + 100 t + fold. 2 classes.
- **Learning rate** = the Bonn Phase 9 `lr_tuned` choice for the binary task, frozen: modal selected lr on Bonn P2
  (ties → smaller lr): Connectogram 1e-3, NVG 1e-4, HVG 1e-4, RP 1e-3, STFT 1e-3, 1D-ResNet 1e-3.
  The tuned arm keeps the same lr.
- **Arm `bonn_frozen`**: candidate c0 (frozen Bonn representation parameters), t ∈ {0,1,2}: 6 × 5 × 3 = 90 runs.
- **Arm `chb_tuned`**: Phase 13 candidates c0–c6 of each method (same table), search with t = 0 (c0 = `bonn_frozen`
  t = 0 run, reused): 6 × 5 × 6 = 180 runs, `train_only` (test never loaded). Per (method, fold): max inner-val
  macro-F1 → min weighted val CE → lowest candidate index. Selection file `chb_selected.json` written once,
  SHA-256 recorded; only then final runs t ∈ {1, 2} of the selected candidate (≤ 60 runs) and all test predictions.
- Budget (estimate, before start): ≤ 330 trainings × ~1–2 min ≈ 6–11 h GPU; test inference ≈ 6 × 3 × 2 arms ×
  ~0.3 M windows ≈ 11 M images ≈ 1–2 h; PNG cache ≈ 20–40 GB. Under the 1-day stop rule.

## 7. Metrics
Decision: argmax (p_ictal > 0.5); no threshold tuning.
- **Window level** (natural distribution, pooled over the 23 test groups, mean over seeds): **AUPRC (primary)**,
  AUROC, macro-F1, sensitivity (ictal recall), specificity, balanced accuracy.
- **Event level**: per record, windows predicted ictal (all non-flat test windows, including boundary and
  peri-ictal) merged when the gap between them ≤ 60 s (cooldown). A seizure is detected if a detection overlaps
  [onset, offset]; a detection overlapping no seizure is one false alarm. Event sensitivity, false alarms per hour
  (hours = evaluated record time outside seizures). Seizures < 20 s reported separately.
- **Uncertainty**: patient-group bootstrap (B = 2000, seed 42; groups resampled with replacement; all methods/arms
  share the resamples), 95 % percentile CI.

## 8. Decision rules
- **R1 — ranking preserved** (primary arm `bonn_frozen`, metric AUPRC): Bonn reference order = Phase 9 `lr_tuned`
  P2 mean macro-F1 (binary task); also P3 reported. Kendall τ_b between the Bonn and CHB orders of the 6 methods;
  CI from the group bootstrap of the CHB order. **Preserved** if τ_b ≥ 0.6 and its CI lower bound > 0;
  **partially preserved** if the CI lower bound > 0 only; **not preserved** otherwise.
- **R2 — baselines vs representations**: paired bootstrap difference (AUPRC; also BA, macro-F1) of every
  representation vs each baseline (8 contrasts), two-sided bootstrap p, Holm over the 8. Reported as on Bonn.
- **R3 — tuned vs frozen**: per method, paired difference `chb_tuned − bonn_frozen` (AUPRC, macro-F1), CI and Holm
  over 6.
- **Heterogeneity (descriptive, Gate E style)**: per-group ictal recall, AUROC; flag a method if the BA CI contains
  0.5 or the recall span over groups with ≥ 10 ictal windows exceeds 0.5. A flag narrows claims, never re-tunes.

## 9. Not allowed
Test windows in any selection (lr, candidate, epoch, threshold, window length, channel). Re-running with other
settings after seeing test results without a new, labelled pre-registration amendment.

> *Edited 2026-12-11 after the fact: one reference to an internal path or project was replaced; nothing else changed. The registered text is in commit `804fd83`.*

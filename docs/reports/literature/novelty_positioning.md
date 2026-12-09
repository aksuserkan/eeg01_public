# Novelty positioning (eeg02, Phase 10)

Evidence IDs (E..) refer to `evidence_matrix.csv`; the search is described in `search_log.md` (update run 2026-12-07).
Statements are limited to what each entry's access level allows. Framing follows the Phase 9 outcome: **scenario C**
(pre-registered rule; `docs/results/phase9_decision.json`) and the authors' decision of 2026-12-08, **(ii) lower the
claim + (iii) look for a noise axis in Phases 12–15 under a new pre-registration (exploratory)**.

## 1. What Phase 9 established (numbers used for framing)

P3 (Healthy/Interictal/Ictal), lr-tuned arm, macro-F1, 15 split-folds × 3 training seeds:

| Method | Macro-F1 | Family |
|---|---|---|
| STFT spectrogram + ResNet18 | 0.980 | spectral baseline |
| 1D-ResNet on the raw signal | 0.965 | raw-signal baseline |
| Connectogram (gGram-compatible) | 0.948 | graph (transition) |
| Recurrence plot | 0.941 | recurrence |
| HVG | 0.917 | graph (visibility) |
| NVG | 0.908 | graph (visibility) |

- Best representation vs best baseline: Δ = −0.032, paired bootstrap 95 % CI [−0.042, −0.024], Nadeau–Bengio
  Holm-adjusted p = 0.060 → pre-registered clean outcome **INCONCLUSIVE** (neither "baseline superior" nor
  "competitive"). Fixed-lr arm: Holm p = 0.019 for Connectogram vs STFT.
- No representation met the pre-registered noise criterion (beat both baselines at 20 or 10 dB, Holm over 16 tests)
  or the cost criterion (≤ 0.5× end-to-end time of both baselines). The 1D-ResNet was the fastest and smallest model.

## 2. Literature context for the Phase 9 baselines (task 3)

Bonn numbers from other studies are **not comparable** with ours: most do not state the split unit or split at the
image/window level (E13, E17, E20, E25, E34, E35), several use 2- or 5-class tasks, and none uses repeated grouped CV
with the corrected t-test. They are cited as context only.

| Study | Input → model | Task / protocol | Reported | Access |
|---|---|---|---|---|
| E34 Kashefi Amiri 2025 (Sci Rep 15:32820) | DWT sub-bands → 1D CNN-LSTM | Bonn (+TUSZ, CHB-MIT); split unit not stated | 97.24 % acc. | abstract |
| E32 Ashraf 2026 (preprint) | raw 1D windows → Conv-LSTM / spiking LSTM | Bonn 5-class; recording-level split before windowing; 1 CV repeat | AWGN 20/10/0 dB on test; CPU latency | full text |
| E19 Afzal 2026 | spectrogram images vs time-series models | RNS iEEG, 291 patients, patient-wise | image vs 1D comparison exists outside Bonn | full text |
| E36 Zhang 2026 (CMPB) | spectrogram image sequences | not verifiable | spectrogram images still current input | metadata |
| E17 Sönmez 2026 (CBM 214:111896) | 7 tabular-to-image encodings × 10 backbones | Bonn 2/3/5-class; GroupKFold (group not stated in abstract) | 3-class macro-F1 0.9538 (CoAtNet-0 + GAF) | abstract |
| E20 You 2025 | Gram-matrix images | Bonn 5-class; split not stated | 93.66 % acc. | abstract |
| E25 Goel 2023 | RP images → ResNet-50 features | Bonn A–E; split not verified | 98.21 % acc. | partly read |
| E35 Yang 2025 | DTW-RP images → Inception V3 | Bonn; split not stated | — | abstract |
| E31 Yan 2026 (EIJ 34:100986) | 10 VG variants → 24 network **features** | Bonn + CHB-MIT | WDVG/WHVG2/HVG > NVG for ictal | abstract |

Reading for the paper: spectral and raw-signal deep models are the usual strong references on Bonn, and earlier work
reports high scores for them under weaker or unstated protocols. Our result that they lead the graph/recurrence image
encodings is therefore not a surprise to be explained away.

## 3. Audit of novelty wording in the current draft (task 4)

`grep` over `main.tex` and `sections/00–06` (2026-12-08): no "first", "novel", "to our knowledge", "state of the art",
"outperform", "systematic review", "patient-independent" (as a claim) or "we propose".

| # | Statement | Verdict | Required change (Phase 16) |
|---|---|---|---|
| N1 | Title "… Graph-Based EEG Representations …" | **wrong family**: RP is not a graph | New title (§5) |
| N2 | Comparison of the four encodings presented as the main result | **incomplete** after Phase 9 | Baselines enter the main table and abstract; clean result stated as baselines ahead (Δ, CI, Holm p) |
| N3 | Related Work without E17, E31, E32 | **incomplete** | Add E17 (closest multi-encoding Bonn benchmark), E31 (VG variants as features), E32 (leakage-safe Bonn with AWGN, 1D models) |
| N4 | "We did not find …" hedges | keep only as worded in §4 below, referencing the logged search and the databases not queried |

**Stop list**: "first", "for the first time", "novel" (for any of the four
encodings), "state of the art" (Bonn), "systematic review", "patient-independent" (Bonn), "outperforms" without a
paired test and effect size, "equivalent"/"comparable" for non-significant differences, "robust" for a
representation without a pre-registered test that supports it.

## 4. Research gaps (at most three, each testable)

**G1 — Graph/recurrence image encodings against strong baselines under one protocol.** We did not find a study that
compares visibility-graph, transition-graph (Connectogram) and recurrence-plot *images* of single-channel EEG with a
spectral-image and a raw-signal baseline under one leakage-controlled protocol with identical splits, an equal tuning
budget and training-seed replication. Closest: E17 (GAF/MTF/tabular encodings, no VG/RP per abstract), E31 (VG
variants as features), E18 (artifact task).
*Test (done, Phase 9):* pre-registered pairwise macro-F1 differences with bootstrap CIs and corrected t-tests.
*Status:* answered, negative for the encodings on clean data.

**G2 — Noise added to the raw signal before the image transform.** E32 adds AWGN to raw Bonn test recordings but uses
1D models only; E21 tests RP with noise in a feature pipeline. We did not find a test of these image encodings under
signal-level corruption against baselines exposed to the same corruption.
*Test:* Phase 9 (AWGN; no pre-registered advantage) and Phases 12–14 (coloured noise and artefacts, structural
stability, noise-trained ablation) under a **new pre-registration**; any hypothesis motivated by Phase 9 (e.g. RP at
10 dB, STFT collapse of ictal recall) is labelled *exploratory*.

**G3 — Does the ordering transfer beyond segment-level Bonn?** Bonn image-encoding studies split at segment/image level
or do not report the unit (E13, E17, E20, E25). *Test:* Phase 15 (CHB-MIT, patient-grouped), conditional on approval.
Not claimed until run.

## 5. Contributions under scenario C (ii)

1. A pre-registered, leakage-controlled comparison of three graph-based and one recurrence-based EEG image encoding
   with a spectral (STFT + ResNet18) and a raw-signal (1D-ResNet) baseline: same frozen grouped splits, same lr grid
   for every method, three training seeds, variance decomposed into split and seed parts.
2. A negative result reported with effect sizes: on clean Bonn data none of the encodings exceeded the baselines; the
   best encoding trailed the STFT baseline by 0.032 macro-F1 (95 % CI 0.024–0.042), and no encoding showed the
   pre-registered noise or cost advantage.
3. A reproducible reference implementation (gGram-exact Connectogram, full-segment NVG/HVG, RP) with noise and cost
   profiles, released with all splits, runs and the pre-registration, so later encoding papers can be tested against
   the same baselines.

(Phase 12–15 results may add an exploratory contribution on corruption type; it is not promised here.)

## 6. Title candidates for scenario C (authors choose; RP is not a graph)

- **T1 (recommended):** *Do Graph- and Recurrence-Based Image Representations of EEG Improve Seizure Classification? A
  Pre-Registered, Leakage-Controlled Comparison with Spectral and Raw-Signal Baselines*
- T2: *Graph- and Recurrence-Based EEG Image Representations versus Spectral and Raw-Signal Baselines for Seizure
  Classification: A Leakage-Controlled Benchmark*
- T3: *Accuracy, Noise Sensitivity and Cost of Graph- and Recurrence-Based EEG Image Representations for Seizure
  Classification: A Negative Result Against Strong Baselines*

- **T1-C (chosen 2026-12-09):** *Connectogram, Visibility Graph and Recurrence Plot Images of EEG versus Spectral and Raw-Signal Baselines for Seizure Classification: A Pre-Registered, Leakage-Controlled Comparison*

T1 states the question the data answer and does not pre-empt Phase 12–15. Whatever title is chosen, the abstract must
state that the spectral and raw-signal baselines scored higher on clean data.

## 7. Relation to earlier work by the authors

Decision 2026-12-08: eeg02 is an **independent study**. The authors' only published earlier work is the ICADA 2025
conference paper (`aksu2025`), which applied the Connectogram to Bonn with an image-level split. The trial project
[redacted: internal project] was not published and was discontinued; it is not cited and its results are not used as evidence. Its code,
search queries and templates were reused internally only.

## 8. Open items

1. Read E17 in full (closed access; not read). Check the GroupKFold group, noise/cost reporting and whether any VG/RP
   encoding is included; if it is, narrow G1.
2. Scopus, Web of Science, IEEE Xplore not queried (author with access).
3. Re-run `scripts/23_p10_literature_search.py` shortly before submission and screen the difference.

# Anticipated reviewer criticisms and prepared answers (eeg01)

Updated after Phase 9 (scenario C; authors'
decision 2026-12-08: (ii) lower the claim + (iii) exploratory noise axis in Phases 12–15). Numbers come from
`docs/results/` (D1–D3: Phases 4–6; D1b–D3b and `phase9_decision.json`: Phase 9). "Phase N" marks work not yet done.

| # | Criticism | What the study does | Remaining risk |
|---|---|---|---|
| R1 | Bonn is small (500 segments), old (2001) and near ceiling | Repeated grouped 5-fold CV (3 × 5) × 3 training seeds; variance split into split and seed parts (`d1b_variance.csv`); Limitations state the dataset limits discrimination | **High** until a second dataset is added (Phase 15, CHB-MIT patient-grouped) |
| R2 | Modality confound: Z/O surface vs N/F/S intracranial | P2 (N,F vs S; all intracranial) reported alongside P3; amplitude-only logistic regression as shortcut reference (P3 macro-F1 0.648, P2 0.936) | Low–medium |
| R3 | No patient IDs; segment-level CV may leak subject identity | Evaluation defined as "segment-level, subject-dependent"; near-duplicate groups kept together (`--groups qc`); no patient-independent claim | Medium; inherent to Bonn (Phase 15) |
| R4 | **Why use a representation at all? Strong baselines are missing** | Phase 9: STFT + ResNet18 and 1D-ResNet with the same splits, the same lr grid and seeds; pre-registered decision rule. Result reported plainly: STFT 0.980 vs best encoding (Connectogram) 0.948, Δ −0.032, 95 % CI [−0.042, −0.024], Holm p = 0.060; no noise or cost advantage | **Medium–high for acceptance** (negative result); low for validity. Title/abstract must say baselines scored higher on clean data |
| R5 | Fairness of tuning (baselines trained from scratch vs ImageNet; one lr for all) | Equal lr grid {1e-4, 3e-4, 1e-3} for all six methods, selected on internal validation only; `lr_selection.json` hashed before test prediction; fixed-lr arm reported too; 1D-ResNet from scratch stated | Low–medium. STFT parameters fixed a priori (tuning in Phase 13 with the same budget as the encodings) |
| R6 | Fairness of the encodings (pooling, NVG/HVG full segment vs windowed, RP τ/RR) | Parameters fixed before results; Connectogram is gGram-exact (500/500 bit-identical); Phase 13 validation-only ablation with equal budget planned | Medium until Phase 13 |
| R7 | RP is not a graph | Title and framing changed to "graph- and recurrence-based image representations" (Phase 10; title choice open) | Low once the title is changed |
| R8 | Single seed / seed variance confounded with split | Three training seeds per split (seed = 42 + r + 100·t); variance components reported; seed variance is of the same order as split variance | Low |
| R9 | Multiple testing, dependent folds, "not significant = equivalent" | Nadeau–Bengio corrected t-test + Holm over 15 pairs; paired segment bootstrap CIs (B = 10 000); INCONCLUSIVE outcome reported as such, never as equivalence. Phase 11: pre-registered TOST (±0.02, corrected t) finds no equivalent pair in the primary cell; grouped bootstrap CIs are ~2.5× narrower than corrected-t CIs (test sampling only), so they are not presented as significance evidence | Low |
| R10 | Noise realism (white Gaussian only) | AWGN on the raw signal before preprocessing and transform, test segments only, 5 realizations, clean = OOF sanity; Phase 12 adds pink, 50 Hz, EMG-/EOG-like ("-like" naming) | Medium until Phase 12 |
| R11 | Post-hoc noise story (e.g. "RP is robust at 10 dB") | Pre-registered noise criterion not met by any encoding; RP at 10 dB (P3 0.775 vs 0.731/0.669; P2 0.934 vs 0.862/0.647) reported as **exploratory**; Phases 12–15 under a new pre-registration | Medium: must stay labelled exploratory |
| R12 | Cost numbers from one machine | Single-core CPU + GPU, 10 warm-up + 100 timed, median/IQR, hardware manifest; end-to-end and parameter/FLOP counts for all six methods | Low |
| R13 | Overlap with the closest competitor (Sönmez 2026, CBM) | Cited; difference stated (graph/recurrence encodings, spectral and raw baselines, raw-signal noise, cost) checked against the full text (2026-12-11): it also has 1-s grouped Bonn folds, descriptor-based image-free baselines and leave-one-subject-out CHB-MIT tests (10 patients, 3 encodings), but no visibility graph, recurrence plot, spectrogram image or raw-signal network | Medium |
| R14 | Overlap with the authors' own work (ICADA 2025) | ICADA 2025 cited with full imprint; its 91 % result not compared numerically (different protocol); the extension over the conference paper is stated. eeg01 is an independent study (no other related manuscript by the authors) | Low |
| R15 | Novelty claim rests on a limited search | Logged search (PubMed, Europe PMC, OpenAlex, arXiv; 2026-12-07), not called systematic; access level marked per entry | Medium: Scopus/WoS/IEEE Xplore not queried |

## Pre-submission items that need the authors

- Paper title (candidates in `docs/reports/literature/novelty_positioning.md` §6).
- Printed ICADA 2025 paper title.
- Target journal and quartile in the Clarivate MJL on the submission date (candidate list reused internally:
  CBM, BSPC, CMPB, JBHI, J. Neural Eng.; CBM fit must weigh the Sönmez 2026 overlap).
- İKÇÜ press copyright policy: no separate policy is published on the public web page (author information, 2026-12-11).
- Zenodo DOI and repository URL, funding, competing interests, and CRediT roles. (N/F electrode positions in Andrzejak 2001: resolved 2026-12-09 by
  restricting the Methods text to what the open abstract states; the analysis does not depend on the N/F mapping.)

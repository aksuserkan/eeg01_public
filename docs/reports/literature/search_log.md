# Literature search log (eeg02, Phase 10)

This is a **structured, logged search**, not a systematic review (single screener, no registered protocol, no
risk-of-bias assessment, three databases not queried). The paper must not call it a systematic review.

Baseline: the [redacted: internal project] Q1 Phase 1 search (2026-10-27; 951 unique records screened, evidence entries E01–E30), copied
from `[redacted: internal project]/docs/q1/literature/`. This log adds an update run on **2026-12-07** with the same seven queries (Q1–Q7)
and two new ones (Q8, Q9) for the Phase 9 baselines and for leakage-controlled Bonn work.

## 1. Databases

| Database | Status | Access |
|---|---|---|
| PubMed | queried | NCBI E-utilities, `datetype=pdat` |
| Europe PMC | queried | REST API (abstracts **and** OA full text, so counts are inflated) |
| OpenAlex | queried | relevance-ranked free text; partly stands in for Scopus/WoS/IEEE metadata |
| arXiv | queried | export API, `submittedDate` |
| Scopus, Web of Science | **not queried** | subscription required (open item for an author with access) |
| IEEE Xplore | **not queried** | API key required; IEEE items found through OpenAlex are included |

## 2. Queries and counts (2026-12-07; window 2023–2026 / all years)

Queries: `configs/literature.yaml`; run: `python scripts/23_p10_literature_search.py`; outputs:
`docs/reports/literature/search_runs/20261207/` (`search_counts.csv`, `screening_candidates.csv`,
`new_since_[redacted: internal project].csv`, `search_meta.json`); raw responses under `<data_root>/logs/literature/20261207/`.
No query failed.

| Query | PubMed | Europe PMC | OpenAlex | arXiv |
|---|---|---|---|---|
| Q1 visibility graph + EEG + seizure | 6 / 16 | 33 / 73 | 340 / 769 | 2 / 3 |
| Q2 horizontal visibility + EEG | 5 / 15 | 18 / 52 | 946 / 2211 | 1 / 1 |
| Q3 recurrence plot + EEG + seizure | 2 / 12 | 39 / 94 | 1243 / 2882 | 2 / 3 |
| Q4 connectogram | 2 / 4 | 84 / 196 | 112 / 210 | 0 / 0 |
| Q5 seizure + time-series-to-image + DL | 2 / 3 | 54 / 77 | 30 / 35 | 3 / 6 |
| Q6 seizure + VG/RP/GAF + noise/robustness | 2 / 3 | 76 / 153 | 46 / 93 | 0 / 0 |
| Q7 seizure + patient-independent + image | 7 / 8 | 165 / 251 | 32 / 63 | 12 / 19 |
| Q8 (new) Bonn + spectrogram/STFT/1D-CNN | 6 / 10 | 145 / 248 | 116 / 153 | 0 / 2 |
| Q9 (new) seizure + leakage/subject-wise + Bonn | 1 / 3 | 88 / 317 | 92 / 103 | 3 / 3 |

1301 unique records (≤ 200 per query and database); **484 not among the 951 [redacted: internal project] records**.
OpenAlex counts rose sharply versus 2026-10-27 (e.g. Q3 882 → 1243) because its relevance search is not Boolean;
only screened records matter.

## 3. Screening of the update

1. Automatic title filter on the 484 new records: a representation/baseline/protocol term (*visibility,
   recurrence, connectogram, Gramian, Markov transition, image, spectrogram, STFT, 1D, leak, plot, Bonn,
   benchmark, compar*) **and** an EEG/seizure term, year ≥ 2025 → 33 titles.
2. Manual title/abstract screen (abstracts via OpenAlex, 2026-12-07). Excluded: seizure *recurrence* (clinical),
   MRI/MI-BCI/Alzheimer work, generic ML comparisons without representation or protocol relevance.
   **Included as E31–E36** (`evidence_matrix.csv`):
   - E31 Yan & Zhu 2026 (EIJ): ten VG variants compared as *network features* on Bonn and CHB-MIT.
   - E32 Ashraf et al. 2026 (preprint): leakage-safe recording-level CV on original Bonn, AWGN stress test at
     20/10/0 dB on raw test recordings, McNemar + paired CIs, CPU latency; 1D recurrent/spiking models only.
   - E33 Ayon 2026 (preprint): signal variance alone separates ictal Bonn epochs (UCI variant) — supports the
     amplitude shortcut reference.
   - E34 Kashefi Amiri et al. 2025 (Sci Rep): DWT + 1D CNN-LSTM, Bonn 97.24 % accuracy (protocol not stated).
   - E35 Yang et al. 2025 (IEEE conf.): DTW recurrence plot + Inception V3 on Bonn.
   - E36 Zhang et al. 2026 (CMPB): spectrogram-image sequences for seizure states (metadata only).
3. Closest competitor E17 (Sönmez 2026) re-verified: Crossref — *Computers in Biology and Medicine* **214**,
   article 111896, issue 2026-09, online 2026-08-12, single author Mesut Ersin Sönmez; OpenAlex: **closed access**,
   no repository copy, no abstract in Crossref. Full text **not read**; requested from the authors (open item).

## 4. Text access of new entries

| Access | Entries |
|---|---|
| full text read | E32 (preprint PDF via pdftotext) |
| abstract only | E31 (gold OA, but the publisher site refuses scripted access), E33, E34, E35 |
| metadata only | E36; E17 remains abstract/metadata only (closed) |

## 5. Limitations

As in [redacted: internal project]: single screener; no Scopus/WoS/IEEE Xplore; Europe PMC full-text matching and OpenAlex ranking
inflate counts. Re-run shortly before submission and screen the difference.

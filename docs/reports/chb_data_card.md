# CHB-MIT data card (Phase 15)

Source: PhysioNet CHB-MIT v1.0.0 (ODC-By 1.0), read-only copy; 856 files, SHA-256 equal to the official SHA256SUMS.txt and the stored manifest.

- Records used: 673 (970.6 h), 24 cases, 23 patient groups (chb21 = chb01). Excluded entries: 13 (not in summary: 10; no F7-T7: 3).
- Channel F7-T7; 256 -> 173.6 Hz (polyphase 217/320); window 4096 samples (23.59 s), hop 2048; Bonn preprocessing (0.5-85 Hz, order 4, zero phase) per window.
- Seizures: 185 (median 47 s, IQR 23-74 s); 120 have >= 1 fully-ictal window; 30 are shorter than 20 s.
- Windows: 295361 total; nonictal 285325, peri_ictal 8697, boundary 707, ictal 596, conflict 36. Natural ictal share among task windows: 0.0021.
- Records without clock time (buffer only within the record): 12.

## Folds (patient groups; frozen before windowing)

| fold | role | groups | ictal windows | windows |
|---|---|---|---|---|
| 0 | train | P01, P02, P03, P04, P06, P07, P09, P10, P11, P13, P14, P16, P17, P18, P19, P20, P23, P24 | 323 | 249547 |
| 0 | val | P05, P08, P12 | 133 | 24227 |
| 0 | test | P15, P22 | 140 | 21587 |
| 1 | train | P01, P02, P04, P05, P06, P08, P09, P11, P13, P15, P16, P20, P22, P23, P24 | 453 | 207637 |
| 1 | val | P03, P18, P19 | 48 | 31482 |
| 1 | test | P07, P10, P12, P14, P17 | 95 | 56242 |
| 2 | train | P01, P02, P03, P05, P07, P10, P11, P12, P13, P15, P16, P17, P19, P20, P22 | 438 | 170228 |
| 2 | val | P14, P18, P23 | 40 | 26826 |
| 2 | test | P04, P06, P08, P09, P24 | 118 | 98307 |
| 3 | train | P01, P04, P05, P06, P07, P08, P12, P14, P15, P16, P17, P18, P22, P23, P24 | 424 | 199081 |
| 3 | val | P09, P10, P19 | 50 | 45013 |
| 3 | test | P02, P03, P11, P13, P20 | 122 | 51267 |
| 4 | train | P02, P03, P06, P08, P10, P11, P12, P13, P14, P15, P17, P20, P22, P24 | 416 | 138730 |
| 4 | val | P04, P07, P09 | 59 | 88673 |
| 4 | test | P01, P05, P16, P18, P19, P23 | 121 | 67958 |

Leakage audit: in every fold, train / val / test share 0 patient groups, 0 records, 0 seizures and 0 raw-window hashes (`docs/results/chb_leakage_audit.json`).

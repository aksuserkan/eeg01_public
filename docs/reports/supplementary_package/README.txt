Supplementary package: "A Comparative Evaluation of Graph-Based EEG Representations for Epileptic Seizure Classification"

supplementary.pdf            Supplementary Material (S1 fold-level results, S2 code/data availability, S3 reproducibility checklist)
results/                     All result tables behind the paper (D1 metrics per run and summary, OOF confusion counts,
                             D2 cost, D3 noise results, statistical tests); tables*.csv are the CSV versions of Tables III-VII/S1-S2
reproducibility/splits/      Frozen fold files (P3, P2; 3 repetitions x 5 folds; train/val/test seg_id lists); splits_sha256.csv
reproducibility/common.yaml  Configuration (preprocessing, representation and training parameters)
reproducibility/run_manifest.csv   Per-run seeds, code commit, epochs, stop reason, validation score (120 runs)
reproducibility/checklist.json     Audit result of the reproducibility checklist (5 checks, all passed)
reproducibility/number_check.csv   Every number typed in the manuscript text checked against results/ (all passed)
reproducibility/env.txt, hardware.txt   Software versions and hardware
Code: see the Data and Code Availability statement in the manuscript.

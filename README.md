# EEG02

Comparison of graph-based EEG representations (Connectogram, NVG, HVG, RP) for epileptic seizure classification on the Bonn dataset.
Protocol and rules: `CLAUDE.md`; plan: `todo.md`; phase tasks and reports: `phases/phase_<N>.md`.

Code lives here; data, checkpoints and results live under `paths.data_root` (`configs/common.yaml`, override with `EEG02_DATA_ROOT`).

```
python scripts/00_env.py          # reports/env.txt, hardware.txt
python scripts/01_download.py     # Bonn zips -> bonn/raw (read-only), SHA-256
python scripts/01b_meta_qc.py     # bonn/meta.csv, duplicate QC
python scripts/02_splits.py       # frozen splits
pytest tests/                     # unit + leakage tests
pytest tests/test_splits.py::test_no_leak   # single test
```

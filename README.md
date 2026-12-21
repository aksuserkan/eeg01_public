# EEG01

Code, results and manuscript for *Connectogram, visibility graph and recurrence plot EEG images versus spectral and
raw-signal baselines for seizure classification: a pre-registered, leakage-controlled comparison*.

Four EEG images (Connectogram, NVG, HVG, RP; ResNet18) are compared with an STFT spectrogram (ResNet18) and a 1D-ResNet
on the raw signal, on Bonn (segment-level, subject-dependent) and CHB-MIT (patient-independent). A post hoc check repeats the
Bonn image comparison with EfficientNet-B0 in place of ResNet18.

| Where | What |
|---|---|
| `src/eeg01/` | representations, splits, training, evaluation, statistics |
| `scripts/NN_*.py` | pipeline, in numerical order; each script states its inputs and outputs |
| `configs/common.yaml` | all hyper-parameters and paths |
| `docs/results/`, `docs/figures/` | result tables and figures |
| `docs/reports/preregistration_*.md` | pre-registrations |
| `docs/reports/paper/` | manuscript (LaTeX) |
| `CLAUDE.md`, `todo.md`, `phases/` | instructions to the language-model sessions (protocol, rules), plan and phase reports (Turkish) |

## Use of language models

The code, the experiments and drafts of the documents were produced with Claude (Anthropic) through Claude Code, under
the direction of the authors, who approved each phase; commits made this way carry a `Co-Authored-By: Claude` line.
`CLAUDE.md`, `todo.md` and `phases/` are the instructions given to these sessions and their phase reports. They are
kept for transparency; only the name of an unpublished internal project and local paths were redacted (see the
manuscript's Methods). The checks below are the means by which the output was verified.

## Setup

```
pip install -r requirements.txt          # Python 3.11
export EEG01_DATA_ROOT=/path/to/data     # raw data, caches and checkpoints (large; not in git)
python scripts/01_download.py            # Bonn; CHB-MIT 1.0.0 comes from PhysioNet (https://doi.org/10.13026/C2K01R)
```

Set `paths.code_root` and `paths.docs_root` in `configs/common.yaml` to your clone (or the environment variables
`EEG01_CODE_ROOT` and `EEG01_DOCS_ROOT`).

Runs record the commit hash of the history in which they were made. That history was rewritten before release
(see Methods); `docs/reports/repro/commit_map.csv` maps every recorded hash to the released one.

## Checks

```
pytest tests/                            # unit and leakage tests (some need the Bonn data)
pytest tests/test_data_splits.py         # one file
python scripts/12_check_numbers.py       # every number in the manuscript against docs/results
```

## License

Code (`src/`, `scripts/`, `tests/`, `configs/`): MIT, see `LICENSE`. Documents, results and figures (`docs/`): CC BY 4.0,
see `LICENSE-docs` (the Springer Nature template files are excluded). No EEG data are included.

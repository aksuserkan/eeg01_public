"""Phase 16: rebuild docs/reports/supplementary_package/ and its .zip from the current results (no computation).

The package is regenerated from scratch. Pre-registration documents are copied with their SHA-256.
"""
import hashlib
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02.config import data_root, docs_root, load_config  # noqa: E402

cfg = load_config()
docs, root = docs_root(cfg), data_root(cfg)
rep = docs / "reports"
pk = rep / "supplementary_package"
if pk.exists():
    shutil.rmtree(pk)
for d in ("results/tables", "reproducibility", "preregistrations", "chbmit/splits", "figures"):
    (pk / d).mkdir(parents=True)
shutil.copy(rep / "paper" / "supplementary.pdf", pk)
for f in sorted((docs / "results").iterdir()):
    if f.is_file():
        shutil.copy(f, pk / "results")
for f in sorted((docs / "results" / "tables").glob("*")):
    shutil.copy(f, pk / "results" / "tables")
for f in sorted((docs / "figures").glob("*.pdf")):
    shutil.copy(f, pk / "figures")
for f in sorted((rep / "repro").iterdir()):
    (shutil.copytree if f.is_dir() else shutil.copy)(f, pk / "reproducibility" / f.name)
for n in ("env.txt", "hardware.txt"):
    shutil.copy(rep / n, pk / "reproducibility")
shutil.copy(root / "chbmit" / "splits" / "group5.csv", pk / "chbmit" / "splits")
shutil.copy(rep / "chb_data_card.md", pk / "chbmit")
lines = []
for f in sorted(rep.glob("preregistration_phase*.md"), key=lambda p: int(re.search(r"(\d+)\.md", p.name).group(1))):
    txt = f.read_text()
    (pk / "preregistrations" / f.name).write_text(txt)
    lines.append(f"{f.name}  sha256={hashlib.sha256(txt.encode()).hexdigest()}")
(pk / "preregistrations" / "SHA256.txt").write_text("\n".join(lines) + "\n")
(pk / "README.txt").write_text("""Supplementary package: "Connectogram, visibility graph and recurrence plot EEG images versus spectral and
raw-signal baselines for seizure classification: a pre-registered, leakage-controlled comparison"

supplementary.pdf      Supplementary Information (S1-S7)
results/               All result tables behind the paper; results/tables: tables of the paper
figures/               All figures (PDF)
preregistrations/      Pre-registration documents; SHA256.txt lists their hashes
reproducibility/       Configuration, frozen Bonn fold files, run manifests (seeds, commits), audit results
                       (checklist.json), number check of the manuscript text, software versions, hardware
chbmit/                CHB-MIT data card and frozen patient-group folds (no EEG data)
""")
z = shutil.make_archive(str(rep / "supplementary_package"), "zip", rep, "supplementary_package")
print(sum(p.is_file() for p in pk.rglob("*")), "files;", round(Path(z).stat().st_size / 1e6, 1), "MB")

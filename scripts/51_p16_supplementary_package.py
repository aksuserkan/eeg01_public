"""Phase 16: rebuild docs/reports/supplementary_package/ and its .zip from the current results (no computation).

The package is regenerated from scratch. Pre-registration documents are copied; references to an unpublished internal
project are redacted in the copies, each redaction is marked, and the SHA-256 of the unredacted original is listed.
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
    red = re.sub(r"merge with [redacted: internal project]", "[redacted: internal project]", txt)
    red = re.sub(r"[redacted: local path]/raw/chbmit", "[redacted: local path]", red)
    assert "[redacted: internal project]" not in red, f"{f.name}: unredacted reference"
    (pk / "preregistrations" / f.name).write_text(red)
    lines.append(f"{f.name}  sha256(original)={hashlib.sha256(txt.encode()).hexdigest()}  "
                 f"{'redacted copy' if red != txt else 'unchanged copy'}")
(pk / "preregistrations" / "SHA256.txt").write_text("\n".join(lines) + "\n")
(pk / "README.txt").write_text("""Supplementary package: "Connectogram, Visibility Graph and Recurrence Plot Images of EEG versus Spectral and
Raw-Signal Baselines for Seizure Classification: A Pre-Registered, Leakage-Controlled Comparison"

supplementary.pdf      Supplementary Material (S1-S6)
results/               All result tables behind the paper; results/tables: tables of the paper
figures/               All figures (PDF)
preregistrations/      Pre-registration documents; SHA256.txt lists the hash of each original and marks redacted copies
reproducibility/       Configuration, frozen Bonn fold files, run manifests (seeds, commits), audit results
                       (checklist.json), number check of the manuscript text, software versions, hardware
chbmit/                CHB-MIT data card and frozen patient-group folds (no EEG data)
""")
cy = pk / "reproducibility" / "common.yaml"
cy.write_text(re.sub(r"[^\s\"']*[redacted: internal project][^\s\"']*", "[redacted]", cy.read_text()))
left = [p for p in pk.rglob("*") if p.is_file() and p.suffix in {".txt", ".md", ".json", ".csv", ".yaml", ".tex"}
        and "[redacted: internal project]" in p.read_text(errors="ignore")]
assert not left, f"internal references left: {left}"
z = shutil.make_archive(str(rep / "supplementary_package"), "zip", rep, "supplementary_package")
print(sum(p.is_file() for p in pk.rglob("*")), "files;", round(Path(z).stat().st_size / 1e6, 1), "MB")

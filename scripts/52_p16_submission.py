"""Phase 16: build the journal submission folder docs/reports/submission/ (no computation).

manuscript.tex is main.tex with every section, table and the bibliography inlined, so it compiles on its own with the
class file and the figures. Run after building the PDFs in docs/reports/paper.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02.config import docs_root, load_config  # noqa: E402

docs = docs_root(load_config())
paper = docs / "reports" / "paper"
out = docs / "reports" / "submission"
out.mkdir(exist_ok=True)
for f in out.glob("*"):
    if f.name != "cover_letter.md":  # edited by hand
        f.unlink()


def inline(t: str) -> str:
    def rep(m):
        n = m.group(1).replace(r"\tabdir", str(docs / "results" / "tables"))
        p = Path(n) if Path(n).is_absolute() else paper / n
        return inline((p if p.suffix else p.with_suffix(".tex")).read_text().rstrip())
    return re.sub(r"\\input\{([^}]*)\}", rep, t)


t = inline(re.sub(r"(?m)^%.*\n", "", (paper / "main.tex").read_text()))
t = re.sub(r"(?m)^\\(graphicspath|newcommand\{\\tabdir\}).*\n", "", t)
t = t.replace(r"\bibliography{refs}", (paper / "main.bbl").read_text())
figs = re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", t)
for i, f in enumerate(figs, 1):
    shutil.copy(docs / "figures" / f, out / f"Figure{i}.pdf")
    t = t.replace("{%s}" % f, "{Figure%d.pdf}" % i)
(out / "manuscript.tex").write_text(t)
shutil.copy(paper / "sn-jnl.cls", out)
shutil.copy(paper / "sn-nature.bst", out)
shutil.copy(paper / "supplementary.pdf", out / "Supplementary_Information.pdf")
for _ in range(3):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "manuscript"], cwd=out, stdout=subprocess.DEVNULL)
log = (out / "manuscript.log").read_text(errors="ignore")
bad = re.findall(r"(?m)^!.*|.*undefined.*", log)
for e in ("aux", "log", "out"):
    (out / f"manuscript.{e}").unlink(missing_ok=True)
txt = lambda p: subprocess.run(["pdftotext", p, "-"], capture_output=True, text=True).stdout  # noqa: E731
# characters, not lines: pdftotext orders rotated figure labels arbitrarily
same = sorted("".join(txt(out / "manuscript.pdf").split())) == sorted("".join(txt(paper / "main.pdf").split()))
print(f"{len(figs)} figures; LaTeX problems: {bad}; text identical to main.pdf: {same}; "
      f"{(out / 'manuscript.pdf').stat().st_size / 1e6:.2f} MB (limit 3)")
for p in (out / "manuscript.pdf", out / "Supplementary_Information.pdf"):
    n = txt(p).count("[CHECK")
    print(f"open [CHECK] items in {p.name}: {n}")
sys.exit(bool(bad) or not same)

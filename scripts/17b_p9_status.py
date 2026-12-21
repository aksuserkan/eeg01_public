"""Phase 9 training status: trained runs per method/protocol (from TRAINED/DONE markers) + worker ETAs."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01.config import data_root, load_config  # noqa: E402
from eeg01.train import LR_GRID, is_trained, run_dir  # noqa: E402

cfg = load_config()
methods = ["connectogram", "nvg", "hvg", "rp", "stft", "resnet1d"]
tot = done = 0
print(f"{'method':12s} " + " ".join(f"{P:>9s}" for P in ("P3", "P2")))
for m in methods:
    cells = []
    for P in ("P3", "P2"):
        js = [(r, k, lr, t) for lr in LR_GRID for r in range(3) for k in range(5) for t in range(3)]
        n = sum(is_trained(run_dir(cfg, P, m, r, k, lr, t)) for r, k, lr, t in js)
        cells.append(f"{n:4d}/{len(js)}")
        tot += len(js); done += n
    print(f"{m:12s} " + " ".join(cells))
print(f"TOTAL {done}/{tot} ({100 * done / tot:.1f}%)")
etas = []
for f in sorted((data_root(cfg) / "logs").glob("phase9_progress_w*.json")):
    w = json.loads(f.read_text())
    age = time.time() - f.stat().st_mtime
    etas.append(w["eta_s"])
    print(f"worker {w['worker']}: {w['done']}/{w['total']}  ETA {w['eta_s'] / 60:.1f} min  last={w['last']} "
          f"(updated {age:.0f}s ago)")
if etas:
    print(f"Estimated remaining: {max(etas) / 60:.1f} min")

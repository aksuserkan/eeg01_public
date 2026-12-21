"""40 Hz low-pass control: image cache (--cache) and training grid (--worker i --n-workers n). Resumable.

Pre-registration: docs/reports/preregistration_lp40.md. Caches: cache/lp40_{method}/clean; runs: runs/{P}/lp40_{method}.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from eeg01 import lp40  # noqa: E402
from eeg01.config import data_root, load_config  # noqa: E402
from eeg01.data import load_signals  # noqa: E402

IMG = [m for m in lp40.METHODS if m != "resnet1d"]
CFG = load_config()


def job(a):
    sid, x = a
    for m in IMG:
        out = data_root(CFG) / "cache" / f"lp40_{m}" / "clean" / f"{sid}.png"
        if out.exists():
            continue
        img = lp40.transform(m, x)
        assert img.shape == (224, 224, 3) and img.dtype == np.uint8 and img.max() > 0, (sid, m)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.png")
        Image.fromarray(img).save(tmp, format="PNG")
        tmp.rename(out)


ap = argparse.ArgumentParser()
ap.add_argument("--cache", action="store_true")
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--n-workers", type=int, default=1)
a = ap.parse_args()
if a.cache:
    ids, X = load_signals(lp40.lp40_cfg(CFG), preprocessed=True)
    assert np.isfinite(X).all()
    with Pool(10) as pool:
        for i, _ in enumerate(pool.imap_unordered(job, list(zip(ids, X)), chunksize=2), 1):
            if i % 100 == 0:
                print(f"cache {i}/{len(ids)}", flush=True)
    for m in IMG:
        assert len(list((data_root(CFG) / "cache" / f"lp40_{m}" / "clean").glob("*.png"))) == len(ids), m
    sys.exit()

from eeg01.train import is_done, run_dir, run_fold  # noqa: E402

jobs = [(P, f"{lp40.PREFIX}{m}", r, k, t) for t in (0, 1, 2) for r in (0, 1, 2) for P in ("P3", "P2")
        for m in lp40.METHODS for k in range(5)]
mine = [j for j in jobs[a.worker::a.n_workers] if not is_done(run_dir(CFG, j[0], j[1], j[2], j[3], None, j[4]))]
t0 = time.time()
for i, (P, m, r, k, t) in enumerate(mine, 1):
    s = run_fold(CFG, P, m, r, k, t=t)
    el = time.time() - t0
    print(f"[{i}/{len(mine)}] {P} {m} r{r} f{k} t{t} valF1={s['best_val_macro_f1']:.3f} | {el/60:.1f}m, "
          f"ETA {el/i*(len(mine)-i)/60:.1f}m", flush=True)

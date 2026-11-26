"""Phase 3: clean 224x224 PNG cache for every method and every segment (resumable).

cache/{method}/clean/{seg_id}.png. Split-independent, per-sample: RP uses the a priori tau=1, so no fold-level
statistics are needed. Existing files are skipped. Aborts (exit 1) on any NaN/Inf signal, wrong shape/dtype,
or blank image.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02.config import data_root, load_config  # noqa: E402
from eeg02.data import load_signals  # noqa: E402
from eeg02.reps import METHODS, transform  # noqa: E402

_ROOT: Path


def _job(args):
    method, sid, x = args
    out = _ROOT / "cache" / method / "clean" / f"{sid}.png"
    if out.exists():
        return method, sid, "skip", None
    img = transform(method, x)
    if img.shape != (224, 224, 3) or img.dtype != np.uint8:
        return method, sid, "bad", f"shape/dtype {img.shape} {img.dtype}"
    if img.max() == 0:
        return method, sid, "bad", "blank image"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.png")
    Image.fromarray(img, "RGB").save(tmp, format="PNG")
    tmp.rename(out)
    return method, sid, "new", None


def main() -> None:
    global _ROOT
    cfg = load_config()
    _ROOT = data_root(cfg)
    ids, X = load_signals(cfg, preprocessed=True)
    if not np.isfinite(X).all():
        sys.exit("ABORT: NaN/Inf in preprocessed signals")
    jobs = [(m, s, x) for m in METHODS for s, x in zip(ids, X)]
    total, done, bad = len(jobs), 0, []
    with Pool(6) as pool:
        for method, sid, status, msg in pool.imap_unordered(_job, jobs, chunksize=4):
            done += 1
            if status == "bad":
                bad.append((method, sid, msg))
            if done % 25 == 0 or done == total:
                n = int(30 * done / total)
                print(f"\r[{'█' * n}{'░' * (30 - n)}] {done}/{total}", end="", flush=True)
    print()
    for m in METHODS:
        n = len(list((_ROOT / "cache" / m / "clean").glob("*.png")))
        print(f"{m}: {n}/{len(ids)} PNG")
    if bad:
        sys.exit(f"ABORT: bad images: {bad[:10]}")


if __name__ == "__main__":
    main()

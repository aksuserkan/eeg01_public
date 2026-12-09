"""Phase 13: clean PNG caches of the non-default image candidates (c1-c6) for all 500 segments.

cache/p13_{method}_{cid}/clean/{seg_id}.png. c0 = existing cache/{method}/clean (not rebuilt). c6 uses the raw cropped
signal (no band-pass); c1-c5 the frozen 0.5-85 Hz preprocessing. Every candidate is fold-independent (no training
statistic), so no per-fold caches. Resumable; aborts on NaN/Inf or blank images. Writes a manifest with the parameters.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import data_root, load_config  # noqa: E402
from eeg02.data import load_signals, preprocess  # noqa: E402
from eeg02.train import git_info  # noqa: E402

IMAGE_METHODS = ["connectogram", "nvg", "hvg", "rp", "stft"]
JOBS = [(m, c) for m in IMAGE_METHODS for c in p13.CIDS[1:]]
_ROOT: Path
_CFG: dict


def _save(img: np.ndarray, p: Path) -> str | None:
    if img.shape != (224, 224, 3) or img.dtype != np.uint8 or img.max() == 0:
        return f"bad image {img.shape} {img.dtype} max={img.max()}"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.png")
    Image.fromarray(img, "RGB").save(tmp, format="PNG")
    tmp.rename(p)
    return None


def _job(args):
    sid, x_raw = args
    xp = preprocess(x_raw, _CFG)
    if not np.isfinite(xp).all():
        return sid, f"NaN/Inf after preprocessing", 0
    n = 0
    for m, c in JOBS:
        out = _ROOT / "cache" / p13.run_name(m, c) / "clean" / f"{sid}.png"
        if out.exists():
            continue
        x = xp if p13.params(m, c)["filter"] else x_raw
        err = _save(p13.transform(m, c, x), out)
        if err:
            return sid, f"{m} {c}: {err}", n
        n += 1
    return sid, None, n


def main() -> None:
    global _ROOT, _CFG
    _CFG = cfg = load_config()
    _ROOT = root = data_root(cfg)
    ids, X = load_signals(cfg, preprocessed=False)
    total, done, new, bad, t0 = len(ids), 0, 0, [], time.time()
    print(f"{total} segments x {len(JOBS)} candidate caches", flush=True)
    with Pool(10) as pool:
        for sid, err, n in pool.imap_unordered(_job, list(zip(ids, X)), chunksize=2):
            done += 1; new += n
            if err:
                bad.append((sid, err))
            if done % 20 == 0 or done == total:
                el = time.time() - t0
                print(f"{done}/{total} segs, {new} new PNG, {el:5.0f}s, ETA {el / done * (total - done):5.0f}s",
                      flush=True)
    if bad:
        sys.exit(f"ABORT: {bad[:10]}")
    for m, c in JOBS:
        assert len(list((root / "cache" / p13.run_name(m, c) / "clean").glob("*.png"))) == total, (m, c)
    (root / "cache" / "phase13_cache_manifest.json").write_text(json.dumps(dict(
        candidates={m: {c: dict(p13.params(m, c), dir=p13.run_name(m, c), label=p13.LABELS[m][i])
                        for i, c in enumerate(p13.CIDS)} for m in p13.METHODS},
        n_clean=total, git=git_info(cfg), time=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1, default=str))
    print("OK")


if __name__ == "__main__":
    main()

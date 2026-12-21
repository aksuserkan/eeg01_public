"""Phase 5 (D3): noisy PNG cache, cache/{method}/snr{db}_s{s}/{seg_id}.png (resumable).

Noise is added to the RAW cropped signal, then the same preprocessing + representation chain is applied.
Only segments that appear in some fold's TEST list are noised (union over P3/P2, all reps/folds); per-fold
evaluation additionally asserts noisy seg_ids ⊆ that fold's test list. Same noise sample for all methods.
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
from eeg01.config import data_root, load_config  # noqa: E402
from eeg01.data import load_signals, preprocess  # noqa: E402
from eeg01.noise import N_REALIZATIONS, SNRS_DB, noise_seed, noisy_signal, subdir  # noqa: E402
from eeg01.reps import METHODS, transform  # noqa: E402
from eeg01.splits import load_split  # noqa: E402
from eeg01.train import git_info  # noqa: E402

_ROOT: Path
_CFG: dict


def _job(args):
    sid, x_raw, snr, s = args
    outs = {m: _ROOT / "cache" / m / subdir(snr, s) / f"{sid}.png" for m in METHODS}
    todo = [m for m, p in outs.items() if not p.exists()]
    if not todo:
        return sid, "skip", None
    xp = preprocess(noisy_signal(sid, x_raw, snr, s), _CFG)
    if not np.isfinite(xp).all():
        return sid, "bad", "NaN/Inf after preprocessing"
    for m in todo:
        img = transform(m, xp)
        if img.shape != (224, 224, 3) or img.dtype != np.uint8 or img.max() == 0:
            return sid, "bad", f"{m}: bad image {img.shape} {img.dtype} max={img.max()}"
        p = outs[m]
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.png")
        Image.fromarray(img, "RGB").save(tmp, format="PNG")
        tmp.rename(p)
    return sid, "new", None


def main() -> None:
    global _ROOT, _CFG
    _CFG = cfg = load_config()
    _ROOT = data_root(cfg)
    test_ids = set()
    for P in ("P3", "P2"):
        for r in cfg["splits"]["repeats"]:
            for k in range(cfg["splits"]["n_folds"]):
                test_ids |= set(load_split(cfg, P, r, k)["test"])
    ids, X = load_signals(cfg, sorted(test_ids), preprocessed=False)
    jobs = [(sid, x, snr, s) for snr in SNRS_DB for s in range(N_REALIZATIONS) for sid, x in zip(ids, X)]
    total, done, bad, t0 = len(jobs), 0, [], time.time()
    print(f"{len(ids)} test segments x {len(SNRS_DB)} SNR x {N_REALIZATIONS} realizations x {len(METHODS)} methods")
    with Pool(10) as pool:
        for sid, status, msg in pool.imap_unordered(_job, jobs, chunksize=4):
            done += 1
            if status == "bad":
                bad.append((sid, msg))
            if done % 50 == 0 or done == total:
                el = time.time() - t0
                eta = el / done * (total - done)
                n = int(30 * done / total)
                print(f"\r[{'█' * n}{'░' * (30 - n)}] {done}/{total}  {el:5.0f}s elapsed, ETA {eta:5.0f}s",
                      end="", flush=True)
    print()
    if bad:
        sys.exit(f"ABORT: {bad[:10]}")
    for m in METHODS:
        for snr in SNRS_DB:
            for s in range(N_REALIZATIONS):
                n = len(list((_ROOT / "cache" / m / subdir(snr, s)).glob("*.png")))
                assert n == len(ids), (m, snr, s, n)
    man = dict(snrs_db=list(SNRS_DB), n_realizations=N_REALIZATIONS, noised_seg_ids=ids,
               p_signal="mean(x_raw^2), raw cropped 4096 samples", seed="sha256(seg_id)[:4] little-endian + s",
               seeds={sid: [noise_seed(sid, 0, s) for s in range(N_REALIZATIONS)] for sid in ids[:3]},
               git=git_info(cfg))
    (_ROOT / "cache" / "noise_manifest.json").write_text(json.dumps(man, indent=1))
    print(f"OK: all {len(METHODS) * len(SNRS_DB) * N_REALIZATIONS} noisy dirs complete ({len(ids)} PNG each)")


if __name__ == "__main__":
    main()

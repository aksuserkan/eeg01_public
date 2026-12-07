"""Phase 9: archive Connectogram v1 data and build clean + noisy PNG caches for Connectogram v2 and STFT.

1. One-time rename (never overwrite): cache/connectogram -> cache/connectogram_v1,
   runs/{P3,P2}/connectogram -> runs/{P3,P2}/connectogram_v1 (v1 = Phases 2-8 results; docs/results files untouched).
2. cache/{connectogram,stft}/clean/{seg_id}.png for all 500 segments.
3. cache/{connectogram,stft}/snr{db}_s{s}/{seg_id}.png for every segment that is in some fold's test list, with the
   existing D3 generator (same seeds/realizations as Phase 5). Resumable; aborts on NaN/Inf or blank image.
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
from eeg02.config import data_root, load_config  # noqa: E402
from eeg02.data import load_signals, preprocess  # noqa: E402
from eeg02.noise import N_REALIZATIONS, SNRS_DB, noisy_signal, subdir  # noqa: E402
from eeg02.reps import connectogram, transform  # noqa: E402
from eeg02.splits import load_split  # noqa: E402
from eeg02.train import git_info  # noqa: E402

METHODS = ["connectogram", "stft"]
_ROOT: Path
_CFG: dict


def archive_v1(root: Path) -> None:
    pairs = [(root / "cache" / "connectogram", root / "cache" / "connectogram_v1")]
    pairs += [(root / "runs" / P / "connectogram", root / "runs" / P / "connectogram_v1") for P in ("P3", "P2")]
    for src, dst in pairs:
        if dst.exists():
            print(f"already archived: {dst}")
            continue
        if src.exists():
            src.rename(dst)
            (dst / "VERSION.txt").write_text("Connectogram v1 (prev copied; Phases 2-8). Archived in Phase 9 §0(a).\n")
            print(f"archived {src} -> {dst}")


def _save(img: np.ndarray, p: Path) -> str | None:
    if img.shape != (224, 224, 3) or img.dtype != np.uint8 or img.max() == 0:
        return f"bad image {img.shape} {img.dtype} max={img.max()}"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.png")
    Image.fromarray(img, "RGB").save(tmp, format="PNG")
    tmp.rename(p)
    return None


def _job(args):
    sid, x_raw, snr, s = args
    outs = {m: _ROOT / "cache" / m / subdir(snr, s) / f"{sid}.png" for m in METHODS}
    todo = [m for m, p in outs.items() if not p.exists()]
    if not todo:
        return sid, "skip", None
    xn = x_raw if snr is None else noisy_signal(sid, x_raw, snr, s)
    xp = preprocess(xn, _CFG)
    if not np.isfinite(xp).all():
        return sid, "bad", "NaN/Inf after preprocessing"
    for m in todo:
        err = _save(transform(m, xp), outs[m])
        if err:
            return sid, "bad", f"{m}: {err}"
    return sid, "new", None


def main() -> None:
    global _ROOT, _CFG
    _CFG = cfg = load_config()
    _ROOT = root = data_root(cfg)
    assert cfg["reps"]["connectogram"]["gGram_compat"] and connectogram.DEFAULT["gGram_compat"], "v2 expected"
    archive_v1(root)
    test_ids = set()
    for P in ("P3", "P2"):
        for r in cfg["splits"]["repeats"]:
            for k in range(cfg["splits"]["n_folds"]):
                test_ids |= set(load_split(cfg, P, r, k)["test"])
    ids, X = load_signals(cfg, preprocessed=False)
    raw = dict(zip(ids, X))
    jobs = [(sid, raw[sid], None, None) for sid in ids]
    jobs += [(sid, raw[sid], snr, s) for snr in SNRS_DB for s in range(N_REALIZATIONS) for sid in sorted(test_ids)]
    total, done, bad, t0 = len(jobs), 0, [], time.time()
    print(f"{len(ids)} clean + {len(test_ids)} test segs x {len(SNRS_DB)} SNR x {N_REALIZATIONS} real. x {METHODS}")
    with Pool(10) as pool:
        for sid, status, msg in pool.imap_unordered(_job, jobs, chunksize=8):
            done += 1
            if status == "bad":
                bad.append((sid, msg))
            if done % 200 == 0 or done == total:
                el = time.time() - t0
                print(f"\r{done}/{total}  {el:5.0f}s, ETA {el / done * (total - done):5.0f}s", end="", flush=True)
    print()
    if bad:
        sys.exit(f"ABORT: {bad[:10]}")
    for m in METHODS:
        assert len(list((root / "cache" / m / "clean").glob("*.png"))) == len(ids)
        for snr in SNRS_DB:
            for s in range(N_REALIZATIONS):
                assert len(list((root / "cache" / m / subdir(snr, s)).glob("*.png"))) == len(test_ids), (m, snr, s)
    (root / "cache" / "phase9_cache_manifest.json").write_text(json.dumps(dict(
        methods=METHODS, connectogram_version="v2 (gGram_compat)", n_clean=len(ids), n_noisy_test=len(test_ids),
        snrs_db=list(SNRS_DB), n_realizations=N_REALIZATIONS, git=git_info(cfg)), indent=1))
    print("OK")


if __name__ == "__main__":
    main()

"""Phase 14 A.1: band-sweep caches cache/{method}/band{fc:.2f}_snr10_s{s}/{seg_id}.png for the 5 image methods, all 500
segments (each is a test segment once per repeat), fc in BAND_CENTERS_HZ, s in {0, 1}. Noise added to the raw cropped
signal, then 0.5-85 Hz preprocessing and the frozen representation. Resumable; aborts on NaN/Inf or blank images.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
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
from eeg01.noise import BAND_CENTERS_HZ, BAND_REALIZATIONS, BAND_SNR_DB, band_perturbed, band_subdir  # noqa: E402
from eeg01.reps import transform  # noqa: E402
from eeg01.train import git_info  # noqa: E402

METHODS = ["connectogram", "nvg", "hvg", "rp", "stft"]
_ROOT: Path
_CFG: dict


def _job(args):
    sid, x_raw = args
    n = 0
    for fc in BAND_CENTERS_HZ:
        for s in range(BAND_REALIZATIONS):
            outs = {m: _ROOT / "cache" / m / band_subdir(fc, s) / f"{sid}.png" for m in METHODS}
            todo = [m for m, p in outs.items() if not p.exists()]
            if not todo:
                continue
            xp = preprocess(band_perturbed(sid, x_raw, fc, BAND_SNR_DB, s), _CFG)
            if not np.isfinite(xp).all():
                return sid, "NaN/Inf", n
            for m in todo:
                img = transform(m, xp)
                if img.shape != (224, 224, 3) or img.max() == 0:
                    return sid, f"bad image {m} {fc} {s}", n
                outs[m].parent.mkdir(parents=True, exist_ok=True)
                tmp = outs[m].with_suffix(".tmp.png")
                Image.fromarray(img, "RGB").save(tmp, format="PNG")
                tmp.rename(outs[m])
                n += 1
    return sid, None, n


def main() -> None:
    global _ROOT, _CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    _CFG = cfg = load_config()
    _ROOT = root = data_root(cfg)
    ids, X = load_signals(cfg, preprocessed=False)
    total, done, new, bad, t0 = len(ids), 0, 0, [], time.time()
    with Pool(a.procs) as pool:
        for sid, err, n in pool.imap_unordered(_job, list(zip(ids, X)), chunksize=1):
            done += 1; new += n
            if err:
                bad.append((sid, err))
            if done % 25 == 0 or done == total:
                el = time.time() - t0
                print(f"{done}/{total} segs, {new} PNG, {el:5.0f}s, ETA {el / done * (total - done):5.0f}s", flush=True)
    if bad:
        sys.exit(f"ABORT: {bad[:10]}")
    for m in METHODS:
        for fc in BAND_CENTERS_HZ:
            for s in range(BAND_REALIZATIONS):
                assert len(list((root / "cache" / m / band_subdir(fc, s)).glob("*.png"))) == total
    (root / "cache" / "phase14_band_manifest.json").write_text(json.dumps(dict(
        methods=METHODS, centers_hz=list(BAND_CENTERS_HZ), snr_db=BAND_SNR_DB, realizations=BAND_REALIZATIONS,
        n_segments=total, git=git_info(cfg), time=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1))
    print("OK")


if __name__ == "__main__":
    main()

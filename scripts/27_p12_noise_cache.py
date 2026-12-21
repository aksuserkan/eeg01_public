"""Phase 12 (D3c): PNG cache for coloured-noise / artifact-like perturbations of the TEST segments (resumable).

cache/{method}/{type}_snr{db}_s{s}/{seg_id}.png for the 5 image methods (Connectogram v2, NVG, HVG, RP, STFT) and every
segment that is in some fold's test list (union over P3/P2). The perturbation is added to the RAW cropped signal and
scaled to the exact SNR (asserted within 0.1 dB); then the unchanged band-pass + representation chain is applied.
1D-ResNet inputs are regenerated on the fly from the same seeds (train.load_signal_inputs).
Also writes docs/results/d3c_snr_check.csv (measured SNR, post-band-pass SNR, 50 Hz peak) and cache/d3c_manifest.json.

Pre-registration: docs/reports/preregistration_phase12.md.
  python scripts/27_p12_noise_cache.py --estimate   # disk estimate from a 25-segment sample (nothing cached)
  python scripts/27_p12_noise_cache.py              # full cache
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import io
import json
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.data import load_signals, preprocess  # noqa: E402
from eeg01.noise import (N_REALIZATIONS, SNR_TOL_DB, SNRS_DB, TYPE_PARAMS, TYPES, measured_snr_db,  # noqa: E402
                         perturbation, spectral_peak_hz, type_seed, type_subdir)
from eeg01.reps import connectogram, transform  # noqa: E402
from eeg01.splits import load_split  # noqa: E402
from eeg01.train import git_info  # noqa: E402

METHODS = ["connectogram", "nvg", "hvg", "rp", "stft"]
_ROOT: Path
_CFG: dict
_EST = False


def _png_bytes(img: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(img, "RGB").save(b, format="PNG")
    return b.getvalue()


def _job(args):
    sid, x_raw, kind, snr, s = args
    outs = {m: _ROOT / "cache" / m / type_subdir(kind, snr, s) / f"{sid}.png" for m in METHODS}
    todo = METHODS if _EST else [m for m, p in outs.items() if not p.exists()]
    n = perturbation(sid, x_raw, kind, snr, s)
    y = x_raw + n
    snr_m = measured_snr_db(x_raw, y)
    bp_x, bp_n = preprocess(x_raw, _CFG), preprocess(n, _CFG)
    chk = dict(seg_id=sid, type=kind, snr=snr, realization=s, measured_snr_db=snr_m,
               bp_snr_db=float(10 * np.log10(np.mean(bp_x ** 2) / np.mean(bp_n ** 2))),
               peak_hz=spectral_peak_hz(n) if kind == "powerline" else np.nan)
    if abs(snr_m - snr) > SNR_TOL_DB:
        return chk, "bad", f"SNR {snr_m:.3f} vs {snr}", {}
    if not todo:
        return chk, "skip", None, {}
    xp = preprocess(y, _CFG)
    if not np.isfinite(xp).all():
        return chk, "bad", "NaN/Inf after preprocessing", {}
    sizes = {}
    for m in todo:
        img = transform(m, xp)
        if img.shape != (224, 224, 3) or img.dtype != np.uint8 or img.max() == 0:
            return chk, "bad", f"{m}: bad image {img.shape} {img.dtype} max={img.max()}", {}
        data = _png_bytes(img)
        sizes[m] = len(data)
        if not _EST:
            p = outs[m]
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp.png")
            tmp.write_bytes(data)
            tmp.rename(p)
    return chk, "new", None, sizes


def main() -> None:
    global _ROOT, _CFG, _EST
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    a = ap.parse_args()
    _EST = a.estimate
    _CFG = cfg = load_config()
    _ROOT = root = data_root(cfg)
    assert cfg["reps"]["connectogram"]["gGram_compat"] and connectogram.DEFAULT["gGram_compat"], "v2 expected"
    test_ids = set()
    for P in ("P3", "P2"):
        for r in cfg["splits"]["repeats"]:
            for k in range(cfg["splits"]["n_folds"]):
                test_ids |= set(load_split(cfg, P, r, k)["test"])
    ids = sorted(test_ids)
    if _EST:
        ids = ids[:: max(1, len(ids) // 25)][:25]
    ids, X = load_signals(cfg, ids, preprocessed=False)
    raw = dict(zip(ids, X))
    conds = [(k, snr, s) for k in TYPES for snr in SNRS_DB for s in range(N_REALIZATIONS)]
    if _EST:
        conds = [(k, snr, 0) for k in TYPES for snr in SNRS_DB]
    jobs = [(sid, raw[sid], k, snr, s) for k, snr, s in conds for sid in ids]
    total, done, bad, chks, sizes, t0 = len(jobs), 0, [], [], [], time.time()
    print(f"{len(ids)} test segs x {len(TYPES)} types x {len(SNRS_DB)} SNR x "
          f"{1 if _EST else N_REALIZATIONS} real. x {len(METHODS)} methods{' [ESTIMATE]' if _EST else ''}")
    with Pool(10) as pool:
        for chk, status, msg, sz in pool.imap_unordered(_job, jobs, chunksize=4):
            done += 1
            chks.append(chk)
            if sz:
                sizes.append(dict(type=chk["type"], snr=chk["snr"], **sz))
            if status == "bad":
                bad.append((chk["seg_id"], chk["type"], chk["snr"], chk["realization"], msg))
            if done % 100 == 0 or done == total:
                el = time.time() - t0
                print(f"\r{done}/{total}  {el:5.0f}s, ETA {el / done * (total - done):5.0f}s", end="", flush=True)
    print()
    if bad:
        sys.exit(f"ABORT: {bad[:10]}")
    if _EST:
        sz = pd.DataFrame(sizes)
        per_img = sz[METHODS].mean()
        n_full = len(test_ids) * len(TYPES) * len(SNRS_DB) * N_REALIZATIONS
        est = per_img * n_full
        print("mean PNG bytes per image:\n" + per_img.round(0).to_string())
        print(f"full cache: {n_full} perturbed segments x {len(METHODS)} methods = {n_full * len(METHODS)} PNG")
        print("estimated disk (GB):\n" + (est / 1e9).round(2).to_string() + f"\nTOTAL {est.sum() / 1e9:.2f} GB")
        print(f"elapsed {time.time() - t0:.0f}s for {total} jobs -> full ETA ~{(time.time() - t0) / total * n_full / 60:.0f} min")
        print(f"free disk: {shutil.disk_usage(root).free / 1e9:.1f} GB")
        return
    for m in METHODS:
        for k, snr, s in conds:
            n = len(list((root / "cache" / m / type_subdir(k, snr, s)).glob("*.png")))
            assert n == len(ids), (m, k, snr, s, n)
    ck = pd.DataFrame(chks).sort_values(["type", "snr", "realization", "seg_id"])
    ck.to_csv(docs_root(cfg) / "results" / "d3c_snr_check.csv", index=False)
    pw = ck[ck.type == "powerline"]
    man = dict(types=list(TYPES), type_params={k: {kk: list(v) if isinstance(v, tuple) else v for kk, v in p.items()}
                                                for k, p in TYPE_PARAMS.items()},
               snrs_db=list(SNRS_DB), n_realizations=N_REALIZATIONS, methods=METHODS, n_segments=len(ids),
               p_signal="mean(x_raw^2), raw cropped 4096 samples; n scaled on realised samples",
               seed="sha256('{seg_id}|{type}')[:4] little-endian + s",
               seeds_example={k: [type_seed(ids[0], k, s) for s in range(N_REALIZATIONS)] for k in TYPES},
               max_abs_snr_error_db=float((ck.measured_snr_db - ck.snr).abs().max()),
               powerline_peak_hz_range=[float(pw.peak_hz.min()), float(pw.peak_hz.max())],
               git=git_info(cfg))
    (root / "cache" / "d3c_manifest.json").write_text(json.dumps(man, indent=1))
    print(f"OK: {len(METHODS) * len(conds)} dirs x {len(ids)} PNG; max |SNR error| "
          f"{man['max_abs_snr_error_db']:.2e} dB; 50 Hz peak in {man['powerline_peak_hz_range']}")


if __name__ == "__main__":
    main()

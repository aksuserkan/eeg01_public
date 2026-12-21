"""Phase 14 A.2-A.3: structure change of noisy vs clean representations, per (segment, condition, method).

Conditions (83 per segment): D3 AWGN and the 4 Phase 12 types x {30,20,10} dB x s 0..4, band sweep (8 centres, 10 dB,
s = 0). Raw-structure metrics are recomputed from the signals (same generators/seeds); image metrics compare the cached
PNGs. Sanity (acceptance): every clean image regenerated here == cache (all 500), and noisy images regenerated for every
10th segment == cache (all conditions, 5 image methods), bit for bit.

Output: data_root/analysis/phase14/structural_pairs.csv.gz (large; not in git) and
docs/results/structural_sanity.json.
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
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01 import phase14 as p14  # noqa: E402
from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.data import load_signals, preprocess  # noqa: E402
from eeg01.noise import (BAND_CENTERS_HZ, N_REALIZATIONS, SNRS_DB, TYPES, band_subdir, perturbed_signal,  # noqa: E402
                         subdir, type_subdir)
from eeg01.reps import transform  # noqa: E402
from eeg01.train import git_info  # noqa: E402

IMG = ["connectogram", "nvg", "hvg", "rp", "stft"]
ALL = IMG + ["resnet1d"]
CONDS = [("awgn", snr, s, subdir(snr, s)) for snr in SNRS_DB for s in range(N_REALIZATIONS)]
CONDS += [(k, snr, s, type_subdir(k, snr, s)) for k in TYPES for snr in SNRS_DB for s in range(N_REALIZATIONS)]
CONDS += [(f"band{fc:.2f}", 10, 0, band_subdir(fc, 0)) for fc in BAND_CENTERS_HZ]
_ROOT: Path
_CFG: dict


def _png(m, sub, sid):
    return np.asarray(Image.open(_ROOT / "cache" / m / sub / f"{sid}.png").convert("RGB"))


def _job(args):
    sid, x_raw, check_noisy = args
    xc = preprocess(x_raw, _CFG)
    sc = p14.structures(xc, ALL)
    clean_img = {m: _png(m, "clean", sid) for m in IMG}
    mism = [f"clean/{m}" for m in IMG if not np.array_equal(transform(m, xc), clean_img[m])]
    rows = []
    for kind, snr, s, sub in CONDS:
        xn = preprocess(perturbed_signal(sid, x_raw, kind, snr, s), _CFG)
        ch = p14.structure_change(sc, p14.structures(xn, ALL))
        for m in ALL:
            r = dict(seg_id=sid, kind=kind, snr=snr, realization=s, method=m, primary=ch[m][p14.PRIMARY[m]], **ch[m])
            if m in IMG:
                im = _png(m, sub, sid)
                r.update(p14.image_change(clean_img[m], im))
                if check_noisy and not np.array_equal(transform(m, xn), im):
                    mism.append(f"{sub}/{m}")
            rows.append(r)
    return sid, rows, mism


def main() -> None:
    global _ROOT, _CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    _CFG = cfg = load_config()
    _ROOT = data_root(cfg)
    ids, X = load_signals(cfg, preprocessed=False)
    chk = set(sorted(ids)[::10])
    out_dir = _ROOT / "analysis" / "phase14"
    out_dir.mkdir(parents=True, exist_ok=True)
    part_dir = out_dir / "parts"
    part_dir.mkdir(exist_ok=True)
    todo = [(sid, x, sid in chk) for sid, x in zip(ids, X) if not (part_dir / f"{sid}.json").exists()]
    print(f"{len(ids)} segments x {len(CONDS)} conditions; {len(todo)} pending", flush=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, (sid, rows, mism) in enumerate(pool.imap_unordered(_job, todo, chunksize=1), 1):
            (part_dir / f"{sid}.json").write_text(json.dumps(dict(rows=rows, mismatches=mism)))
            if mism:
                print(f"\nMISMATCH {sid}: {mism[:5]}", flush=True)
            el = time.time() - t0
            print(f"\r{i}/{len(todo)} {el:6.0f}s ETA {el / i * (len(todo) - i):6.0f}s", end="", flush=True)
    print()
    rows, mism = [], []
    for sid in ids:
        d = json.loads((part_dir / f"{sid}.json").read_text())
        rows += d["rows"]; mism += [f"{sid}:{x}" for x in d["mismatches"]]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "structural_pairs.csv.gz", index=False)
    n_noisy_checked = len(chk) * len(CONDS) * len(IMG)
    (docs_root(cfg) / "results" / "structural_sanity.json").write_text(json.dumps(dict(
        clean_images_checked=len(ids) * len(IMG), noisy_images_checked=n_noisy_checked, mismatches=mism,
        bit_identical=not mism, n_rows=len(df), n_conditions=len(CONDS), git=git_info(cfg)), indent=1))
    print(f"rows {len(df)}, mismatches {len(mism)}")
    if mism:
        sys.exit("STOP: regenerated images differ from cache")


if __name__ == "__main__":
    main()

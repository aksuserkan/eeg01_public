"""Phase 15: PNG cache of CHB-MIT windows (resumable). cache/chb/{method}_{cid}/{win}.png.

--stage c0        frozen representations (c0) of every non-flat window (each is a test window of its fold and may
                  be a train / val window of other folds), 5 image methods.
--stage search    Phase 13 candidates c1-c6 of the sampled train + val windows of all folds (validation search).
--stage selected  selected non-c0 candidates (docs/results/chb_selected.json) on the test windows of their fold.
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
from eeg02 import chb_train as ct  # noqa: E402
from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402

IMAGE_METHODS = ["connectogram", "nvg", "hvg", "rp", "stft"]
cfg = load_config()


def _job(args):
    jobs, idx = args              # jobs: [(method, cid)], idx: window indices
    pre, raw = ct.signals(cfg, "pre"), ct.signals(cfg, "raw")
    n, bad = 0, []
    for i in idx:
        xp, xr = None, None
        for m, c in jobs:
            out = ct.cache_dir(cfg, m, c) / f"{i}.png"
            if out.exists():
                continue
            if xp is None:
                xp, xr = np.asarray(pre[i]), np.asarray(raw[i])
            img = ct.image_of(m, c, xp, xr)
            if img.shape != (224, 224, 3) or img.dtype != np.uint8 or img.max() == 0:
                bad.append((m, c, int(i), f"{img.shape} {img.dtype} max={img.max()}"))
                continue
            tmp = out.with_suffix(".tmp.png")
            Image.fromarray(img, "RGB").save(tmp, format="PNG")
            tmp.rename(out)
            n += 1
    os.sync()                     # crash safety: a 2026-12-10 power loss left zero-length PNGs behind
    return len(idx), n, bad


def plan(stage: str) -> list[tuple[list, np.ndarray]]:
    K = cfg["chbmit"]["n_folds"]
    sampled = np.unique(np.concatenate([np.concatenate([ct.fold_indices(cfg, k)[r] for r in ("train", "val")])
                                        for k in range(K)]))
    if stage == "c0":           # sampled train/val windows first (training can start), then the remaining test windows
        w = ct.windows(cfg)
        rest = np.setdiff1d(w.index[w.label != "flat"].to_numpy(), sampled)
        return [([(m, "c0") for m in IMAGE_METHODS], sampled), ([(m, "c0") for m in IMAGE_METHODS], rest)]
    if stage == "search":
        return [([(m, c) for m in IMAGE_METHODS for c in p13.CIDS[1:]], sampled)]
    sel = json.loads((docs_root(cfg) / "results" / "chb_selected.json").read_text())
    out = []
    for c in sel["cells"]:
        if c["method"] in IMAGE_METHODS and c["selected"] != "c0":
            out.append(([(c["method"], c["selected"])], ct.fold_indices(cfg, c["fold"])["test"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["c0", "search", "selected"])
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    tasks = []
    for jobs, idx in plan(a.stage):   # chunks keep plan order (imap_unordered with 11 procs ~ in order)
        for m, c in jobs:
            ct.cache_dir(cfg, m, c).mkdir(parents=True, exist_ok=True)
        tasks += [(jobs, ch) for ch in np.array_split(idx, max(1, len(idx) // 200))]
    total = sum(len(i) for _, i in tasks)
    n_img = sum(len(j) * len(i) for j, i in tasks)
    print(f"stage {a.stage}: {total} windows, {n_img} images", flush=True)
    done, new, bad, t0 = 0, 0, [], time.time()
    with Pool(a.procs) as p:
        for k, n, b in p.imap(_job, tasks):
            done, new, bad = done + k, new + n, bad + b
            el = time.time() - t0
            print(f"\r  {done}/{total} windows  new {new}  elapsed {el / 60:.1f} min  "
                  f"ETA {el / done * (total - done) / 60:.1f} min", end="", flush=True)
    print()
    if bad:
        (docs_root(cfg) / "results" / f"chb_cache_bad_{a.stage}.json").write_text(json.dumps(bad, indent=1))
        sys.exit(f"ABORT: {len(bad)} bad images, e.g. {bad[:3]}")
    print(f"done: {new} new images in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

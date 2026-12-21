"""Phase 15: test predictions, only after every training and the chb_tuned selection are final.

For each (method, candidate, fold) needed by an arm (bonn_frozen: c0; chb_tuned: selected), the test windows of the
fold (every non-flat window of the test groups) are predicted once by the t in {0,1,2} models.
Output: runs/CHB/{method}_{cid}/fold{k}_t{t}/test_pred.npz (win, p_ictal) + test_pred.json (selection sha256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01 import chb  # noqa: E402
from eeg01 import chb_train as ct  # noqa: E402
from eeg01.config import docs_root, load_config  # noqa: E402
from eeg01.train import git_info, predict  # noqa: E402

cfg = load_config()
K = cfg["chbmit"]["n_folds"]
SEL = docs_root(cfg) / "results" / "chb_selected.json"
CHUNK = 4096


def cells() -> list[tuple[str, str, int]]:
    sel = json.loads(SEL.read_text())
    out = {(m, "c0", k) for m in chb.METHODS for k in range(K)}
    out |= {(c["method"], c["selected"], c["fold"]) for c in sel["cells"]}
    return sorted(out, key=lambda x: (x[2], x[0], x[1]))


def _img(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    sha = hashlib.sha256(SEL.read_bytes()).hexdigest()
    assert (SEL.with_suffix(".sha256")).read_text().strip() == sha, "selection file changed after hashing"
    todo = cells()
    for m, c, k in todo:
        for t in (0, 1, 2):
            assert (ct.run_dir(cfg, m, c, k, t) / "TRAINED").exists(), f"untrained {m} {c} fold{k} t{t}"
    todo = todo[a.worker::a.workers]
    dev = torch.device("cuda")
    pool = ThreadPoolExecutor(8)
    total = sum(len(ct.fold_indices(cfg, k)["test"]) for _, _, k in todo)
    done, t0 = 0, time.time()
    print(f"{len(todo)} cells, {total} test windows x 3 models", flush=True)
    for m, c, k in todo:
        dirs = [ct.run_dir(cfg, m, c, k, t) for t in (0, 1, 2)]
        idx = ct.fold_indices(cfg, k)["test"]
        if all((d / "test_pred.npz").exists() for d in dirs):
            done += len(idx)
            continue
        models = [ct.load_model(cfg, m, c, k, t, dev) for t in (0, 1, 2)]
        prep = ct.prep_fn(m)
        P = [[] for _ in models]
        for i in range(0, len(idx), CHUNK):
            ix = idx[i:i + CHUNK]
            if m == "resnet1d":
                X = ct.load_signal(cfg, c, ix)
            else:
                base = ct.cache_dir(cfg, m, c)
                X = torch.from_numpy(np.stack(list(pool.map(_img, [base / f"{j}.png" for j in ix])))) \
                    .permute(0, 3, 1, 2).contiguous()
            for j, mod in enumerate(models):
                P[j].append(predict(mod, X, dev, bs=256, prep=prep)[:, 1].astype(np.float32))
            done += len(ix)
            el = time.time() - t0
            print(f"\r  {m} {c} fold{k}: {done}/{total} windows  elapsed {el / 60:.1f} min  "
                  f"ETA {el / done * (total - done) / 60:.1f} min", end="", flush=True)
        for d, p in zip(dirs, P):
            np.savez_compressed(d / "test_pred.npz.tmp.npz", win=idx, p_ictal=np.concatenate(p))
            os.sync()
            (d / "test_pred.npz.tmp.npz").rename(d / "test_pred.npz")
            (d / "test_pred.json").write_text(json.dumps(dict(selection_sha256=sha, git=git_info(cfg),
                                                              time=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1))
        print(flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

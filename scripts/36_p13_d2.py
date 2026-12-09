"""Phase 13 D2 (`tuned`): transform cost of every candidate with the D2 method (single-core CPU, 10 warm-up + 100
timed, perf_counter_ns, median/IQR; same a priori segments as Phase 3: measured = every 5th, warm-up = 2, 7, ...).

Time = signal (preprocessed, or raw cropped for the no-filter candidate c6) -> uint8[224,224,3] (for 1D-ResNet:
per-sample normalisation only). Band-pass filtering is excluded, as in D2. Also: raw representation cells, peak traced
RAM (tracemalloc), mean PNG size of the cache. Selected candidates (modal per protocol) are flagged.
Run with no training on the machine. Output: docs/results/d2_tuned.csv.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg02 import bench  # noqa: E402
from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import data_root, docs_root, load_config  # noqa: E402
from eeg02.data import load_signals, preprocess  # noqa: E402
from eeg02.models_1d import zscore  # noqa: E402


def fn(m, cid):
    if m == "resnet1d":
        norm = p13.params(m, cid)["norm"]
        return (lambda x: zscore(x).astype(np.float32)) if norm == "z" else (lambda x: p13.maxabs(x).astype(np.float32))
    return lambda x: p13.transform(m, cid, x)


def main() -> None:
    bench.set_single_core()
    cfg = load_config()
    root, docs = data_root(cfg), docs_root(cfg)
    ids, R = load_signals(cfg, preprocessed=False)
    Xp = np.stack([preprocess(x, cfg) for x in R])
    sel = json.loads((docs / "results" / "ablation_selected.json").read_text())
    modal = {(s["protocol"], s["method"]): s["modal"] for s in sel["stability"]}
    rows = []
    for m in p13.METHODS:
        for cid in p13.CIDS:
            X = Xp if p13.params(m, cid)["filter"] else R
            meas, warm = [X[i] for i in range(0, 500, 5)], [X[i] for i in range(2, 50, 5)]
            f = fn(m, cid)
            for x in warm:
                f(x)
            tt = []
            for x in meas:
                a = time.perf_counter_ns(); f(x); tt.append((time.perf_counter_ns() - a) / 1e6)
            q1, med, q3 = np.percentile(tt, [25, 50, 75])
            peaks = []
            for _ in range(5):
                tracemalloc.start(); f(meas[0]); peaks.append(tracemalloc.get_traced_memory()[1] / 2**20)
                tracemalloc.stop()
            png = root / "cache" / p13.run_name(m, cid) / "clean"
            sizes = np.array([p.stat().st_size for p in png.glob("*.png")]) if m != "resnet1d" else np.array([])
            rs = p13.raw_shape(m, cid)
            rows.append(dict(method=m, cid=cid, label=p13.LABELS[m][p13.CIDS.index(cid)],
                             selected_modal_P3=modal[("P3", m)] == cid, selected_modal_P2=modal[("P2", m)] == cid,
                             total_ms_median=med, total_ms_q1=q1, total_ms_q3=q3, total_ms_iqr=q3 - q1,
                             raw_shape="x".join(map(str, rs)), raw_cells=int(np.prod(rs)),
                             peak_ram_mb=float(np.median(peaks)),
                             png_mean_kb=sizes.mean() / 1024 if sizes.size else np.nan, png_n=int(sizes.size)))
            print(f"{m:12s} {cid} {med:9.2f} ms  {rows[-1]['label']}", flush=True)
    df = pd.DataFrame(rows)
    c0 = df[df.cid == "c0"].set_index("method").total_ms_median
    df["time_ratio_vs_c0"] = df.total_ms_median / df.method.map(c0)
    df.to_csv(docs / "results" / "d2_tuned.csv", index=False)
    print("OK")


if __name__ == "__main__":
    main()

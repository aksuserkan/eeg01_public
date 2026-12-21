"""Phase 3 / D2: transform-cost benchmark -> results/d2_transform.csv, figures/d2_transform.{png,pdf}.

Benchmark segments are chosen a priori (class-balanced, index-spaced): measured = every 5th segment
(100 segments), warm-up = indices 2, 7, ... (10 segments). No performance data is involved.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg01 import bench  # noqa: E402
from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.data import load_signals  # noqa: E402
from eeg01.reps import METHODS  # noqa: E402

LABEL = {"connectogram": "Connectogram", "nvg": "NVG", "hvg": "HVG", "rp": "RP"}


def main() -> None:
    bench.set_single_core()
    cfg = load_config(); root = data_root(cfg)
    docs = docs_root(cfg)
    ids, X = load_signals(cfg, preprocessed=True)
    meas = [X[i] for i in range(0, 500, 5)]
    warm = [X[i] for i in range(2, 50, 5)]
    assert len(meas) == 100 and len(warm) == 10
    cache = root / "cache"
    rows = []
    for m in METHODS:
        print(f"[{m}]", flush=True)
        r = {"method": m} | bench.time_method(m, warm, meas)
        s1, s2 = bench.STAGES[m]
        raw = s1(meas[0])
        r |= bench.raw_nbytes(m, raw)
        r["peak_ram_mb"] = bench.peak_ram(m, meas[0])
        sizes = np.array([p.stat().st_size for p in (cache / m / "clean").glob("*.png")])
        r |= dict(png_n=len(sizes), png_mean_kb=sizes.mean() / 1024, png_total_mb=sizes.sum() / 2**20)
        r["uint8_rgb_kb"] = 224 * 224 * 3 / 1024
        rows.append(r)
    df = pd.DataFrame(rows)
    (docs / "results").mkdir(exist_ok=True); (docs / "figures").mkdir(exist_ok=True)
    df.to_csv(docs / "results" / "d2_transform.csv", index=False)

    # implementation-language comparison: ts2vg (C) vs pure NumPy NVG
    t_c, t_py, same = [], [], []
    for x in meas[:5]:
        a = time.perf_counter_ns(); e1 = bench.ts2vg_nvg_edges(x); b = time.perf_counter_ns()
        e2 = bench.nvg_numpy_edges(x); c = time.perf_counter_ns()
        t_c.append((b - a) / 1e6); t_py.append((c - b) / 1e6); same.append(e1 == e2)
    impl = dict(ts2vg_nvg_edges_ms_median=float(np.median(t_c)), numpy_nvg_edges_ms_median=float(np.median(t_py)),
                edge_sets_identical=[bool(s) for s in same], n_segments=5)
    (docs / "results" / "d2_impl_language.json").write_text(json.dumps(impl, indent=2))
    print(json.dumps(impl))

    # figure: log-scale bars
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    names = [LABEL[m] for m in df.method]
    col = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    ax[0].bar(names, df.total_ms_median, yerr=[df.total_ms_median - df.total_ms_q1, df.total_ms_q3 - df.total_ms_median], color=col, capsize=3)
    ax[0].set_yscale("log"); ax[0].set_ylabel("transform time (ms / segment)"); ax[0].set_title("(a) Time, median (IQR)")
    ax[1].bar(names, df.raw_bytes_dense_bool / 2**20, color=col); ax[1].set_yscale("log")
    ax[1].set_ylabel("raw representation (MB, dense 1 B/cell)"); ax[1].set_title("(b) Raw size")
    ax[2].bar(names, df.png_mean_kb, color=col); ax[2].set_yscale("log"); ax[2].set_ylabel("224×224 PNG (KB)"); ax[2].set_title("(c) PNG size")
    for a in ax: a.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(docs / "figures" / f"d2_transform.{ext}", dpi=300)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(df.round(3).T)


if __name__ == "__main__":
    main()

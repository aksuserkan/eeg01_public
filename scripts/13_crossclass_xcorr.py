"""Cross-class near-duplicate screen (read-only over raw data).

For every pair of segments, the maximum normalized cross-correlation (z-scored raw
signals, |lag| <= 256, same measure as the L9 QC in 01b_meta_qc.py) is computed and
summarized per class block. The block of interest is interictal (N, F) vs ictal (S):
a high value there would mean that an ictal segment has a near-copy in the
interictal class, which could leak label information across classes.

Output: docs/results/qc_crossclass_xcorr.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.data import load_signals  # noqa: E402
from eeg02.qc import max_norm_xcorr  # noqa: E402

BLOCKS = {
    "interictal(N,F)_vs_ictal(S)": ("NF", "S"),
    "healthy(Z,O)_vs_interictal(N,F)": ("ZO", "NF"),
    "healthy(Z,O)_vs_ictal(S)": ("ZO", "S"),
    "within_ictal(S)": ("S", "S"),
    "within_interictal(N,F)": ("NF", "NF"),
    "within_healthy(Z,O)": ("ZO", "ZO"),
}


def summarize(M: np.ndarray, sets: np.ndarray, a: str, b: str, thr: float) -> dict:
    ia, ib = np.isin(sets, list(a)), np.isin(sets, list(b))
    S = M[np.ix_(ia, ib)].copy()
    if a == b:  # unordered pairs only
        S = S[np.triu_indices_from(S, k=1)]
    v = S[~np.isnan(S)].ravel()
    return dict(n_pairs=int(v.size), max=float(v.max()), p99=float(np.quantile(v, 0.99)),
                median=float(np.median(v)), n_ge_threshold=int((v >= thr).sum()),
                n_ge_0_90=int((v >= 0.90).sum()))


def main() -> None:
    cfg = load_config()
    thr = cfg["qc"]["dup_xcorr_threshold"]
    ids, X = load_signals(cfg)  # raw, cropped to 4096
    M = max_norm_xcorr(X, max_lag=256)
    sets = np.array([s[0] for s in ids])
    out = dict(threshold=thr, max_lag=256,
               blocks={k: summarize(M, sets, a, b, thr) for k, (a, b) in BLOCKS.items()})
    path = docs_root(cfg) / "results" / "qc_crossclass_xcorr.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

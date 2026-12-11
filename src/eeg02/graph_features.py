"""24 network features of a visibility graph (docs/reports/preregistration_graph_features.md §3)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy import stats

from .reps._visibility import adjacency

DEG_BINS = [(0, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 8), (9, 12), (13, 20), (21, 40), (41, None)]
NAMES = (["deg_mean", "deg_sd", "deg_skew", "deg_kurt", "deg_logmax", "deg_entropy"]
         + [f"deg_{a}_{b}" for a, b in DEG_BINS] + ["assortativity", "clustering", "transitivity",
                                                     "len_logmean", "len_logsd", "len_gt8", "len_gt32", "len_gt128"])


def graph_features(a: sp.csr_matrix) -> np.ndarray:
    """a: symmetric binary adjacency without self-loops."""
    a = a.tocsr()
    d = np.asarray(a.sum(1)).ravel()
    tri2 = np.asarray(a.multiply(a @ a).sum(1)).ravel()          # 2 x triangles per node
    pairs = d * (d - 1)
    p = np.bincount(d.astype(int)) / d.size
    p = p[p > 0]
    up = sp.triu(a, 1).tocoo()
    x, y = np.r_[d[up.row], d[up.col]], np.r_[d[up.col], d[up.row]]
    ln = np.abs(up.row - up.col).astype(float)
    share = [np.mean((d >= lo) & (d <= (np.inf if hi is None else hi))) for lo, hi in DEG_BINS]
    cc = np.divide(tri2, pairs, out=np.zeros_like(tri2), where=pairs > 0)
    assort = np.corrcoef(x, y)[0, 1] if x.std() > 0 else 0.0
    skew, kurt = (stats.skew(d), stats.kurtosis(d)) if d.std() > 0 else (0.0, 0.0)
    trans = tri2.sum() / pairs.sum() if pairs.sum() > 0 else 0.0
    out = np.array([d.mean(), d.std(), skew, kurt, np.log(d.max()), -(p * np.log(p)).sum(), *share, assort, cc.mean(),
                    trans, np.log(ln).mean(), np.log(ln).std(), *[np.mean(ln > t) for t in (8, 32, 128)]])
    assert out.size == len(NAMES) == 24 and np.isfinite(out).all()
    return out


def features(x: np.ndarray, kind: str) -> np.ndarray:
    return graph_features(adjacency(x, kind))

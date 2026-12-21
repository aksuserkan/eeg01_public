"""NVG/HVG ortak gövdesi: ts2vg kenarları -> seyrek komşuluk -> alan havuzlama."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import ts2vg

from .common import area_matrix, check_signal, normalize_by_max, to_uint8_rgb


def adjacency(x: np.ndarray, kind: str) -> sp.csr_matrix:
    """Yönsüz, ağırlıksız, simetrik (N,N) bool komşuluk (köşegen boş)."""
    cls = {"nvg": ts2vg.NaturalVG, "hvg": ts2vg.HorizontalVG}[kind]
    e = np.asarray(cls(directed=None, weighted=None).build(x).edges, dtype=np.int64).reshape(-1, 2)
    r = np.concatenate([e[:, 0], e[:, 1]])
    c = np.concatenate([e[:, 1], e[:, 0]])
    return sp.csr_matrix((np.ones(r.size, dtype=np.float64), (r, c)), shape=(x.size, x.size))


def transform(x, kind: str, size: int = 224) -> np.ndarray:
    x = check_signal(x)
    a = adjacency(x, kind)
    p = area_matrix(a.shape[0], size)
    pooled = np.asarray(((p @ a) @ p.T).todense())        # blok başına kenar yoğunluğu
    return to_uint8_rgb(normalize_by_max(pooled))


def raw_shape(n: int = 4096) -> tuple:
    return (n, n)

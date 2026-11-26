"""Recurrence Plot: gömme m=3, tau=1 (a priori), Öklid, örnek başına sabit recurrence rate %10, ikili -> 224x224.

eps = off-diagonal gömme uzaklıklarının %10 kantili, dolayısıyla RP ölçek ve öteleme değişmezdir.
Ham ikili RP (N-(m-1)tau)^2 = 4094^2; alan havuzlamadan sonra örnek başına maksimuma bölünür."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist, pdist

from .common import area_matrix, check_signal, normalize_by_max, to_uint8_rgb

DEFAULT = dict(m=3, tau=1, recurrence_rate=0.10)


def embed(x: np.ndarray, m: int, tau: int) -> np.ndarray:
    n = x.size - (m - 1) * tau
    return np.stack([x[i * tau:i * tau + n] for i in range(m)], axis=1)


def recurrence(x, p: dict | None = None) -> np.ndarray:
    """Ham ikili RP (bool, (N-(m-1)tau)^2). Köşegen (i=j) 1'dir."""
    p = {**DEFAULT, **(p or {})}
    v = embed(check_signal(x), p["m"], p["tau"])
    eps = np.quantile(pdist(v), p["recurrence_rate"])        # off-diagonal çiftler
    return cdist(v, v) <= eps


def transform(x, p: dict | None = None, size: int = 224) -> np.ndarray:
    r = recurrence(x, p)
    a = area_matrix(r.shape[0], size).astype(np.float32)
    pooled = (a @ r.astype(np.float32)) @ a.T
    return to_uint8_rgb(normalize_by_max(pooled.astype(np.float64)))


def raw_shape(n: int = 4096, p: dict | None = None) -> tuple:
    p = {**DEFAULT, **(p or {})}
    k = n - (p["m"] - 1) * p["tau"]
    return (k, k)

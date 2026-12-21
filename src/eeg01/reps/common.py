"""Ortak yardımcılar: girdi doğrulama, alan (area) yeniden örnekleme, uint8 dönüşümü."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

N_SAMPLES = 4096
SIZE = 224


def check_signal(x, n: int = N_SAMPLES) -> np.ndarray:
    """1-B, sonlu, uzunluğu tam n olan float64 dizi döndür; aksi halde ValueError."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size != n:
        raise ValueError(f"expected 1-D signal of length {n}, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("signal contains NaN/Inf")
    return x


@lru_cache(maxsize=None)
def area_matrix(n_in: int, n_out: int) -> sp.csr_matrix:
    """(n_out, n_in) seyrek matris: çıktı i, [i*n_in/n_out, (i+1)*n_in/n_out) aralığının
    girdi pikselleriyle örtüşme oranlarının ağırlıklı ortalaması (satır toplamı 1).

    Küçültmede cv2.INTER_AREA ile aynıdır; büyütmede yeni değer üretmeyen kutu (box) süzgeçtir.
    """
    scale = n_in / n_out
    rows, cols, vals = [], [], []
    for i in range(n_out):
        a, b = i * scale, (i + 1) * scale
        for k in range(int(np.floor(a)), min(int(np.ceil(b)), n_in)):
            w = min(b, k + 1) - max(a, k)
            if w > 1e-12:
                rows.append(i), cols.append(k), vals.append(w / scale)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_out, n_in))


def area_resize(a, size: int = SIZE) -> np.ndarray:
    """(H, W) yoğun ya da seyrek matris -> (size, size) float64, alan ağırlıklı ortalama."""
    h, w = a.shape
    left = area_matrix(h, size)
    right = area_matrix(w, size).T
    out = left @ a @ right if not sp.issparse(a) else (left @ a) @ right
    return np.asarray(out.todense() if sp.issparse(out) else out, dtype=np.float64)


def to_uint8_rgb(img01: np.ndarray) -> np.ndarray:
    """[0,1] (224,224) -> kanal kopyalı uint8 (224,224,3); [0,1] (224,224,3) -> uint8."""
    img01 = np.clip(img01, 0.0, 1.0)
    u8 = np.rint(img01 * 255.0).astype(np.uint8)
    return np.repeat(u8[:, :, None], 3, axis=2) if u8.ndim == 2 else u8


def normalize_by_max(a: np.ndarray) -> np.ndarray:
    """Örnek başına ölçekleme: en büyük değer 1 olur (hepsi 0 ise değişmez)."""
    m = a.max()
    return a / m if m > 0 else a

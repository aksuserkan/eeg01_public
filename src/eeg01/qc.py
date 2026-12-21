"""L9: duplikat / yakın-duplikat kontrolü (SHA-256 + maks. normalize çapraz-korelasyon)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def max_norm_xcorr(X: np.ndarray, max_lag: int = 256) -> np.ndarray:
    """Tüm çiftler için |lag|<=max_lag üzerinde maksimum normalize çapraz-korelasyon [-1,1].

    Her segment z-skorlanır, korelasyon /N ile normalize edilir (lag 0'da Pearson r).
    Doğrusal (sıfır dolgulu) çapraz-korelasyon FFT ile hesaplanır.
    """
    n, N = X.shape
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    L = 2 * N
    F = np.fft.rfft(Z, n=L, axis=1)
    M = np.full((n, n), np.nan)
    for i in range(n):
        c = np.fft.irfft(F[i] * np.conj(F[i:]), n=L, axis=1) / N  # c[k, lag]
        lags = np.concatenate([c[:, :max_lag + 1], c[:, -max_lag:]], axis=1)
        M[i, i:] = lags.max(axis=1)
    return M


def find_duplicates(ids: list[str], X: np.ndarray, sha: list[str], threshold: float, max_lag: int = 256):
    """(pairs_df, groups) — groups: seg_id -> grup etiketi (bağlı bileşenler)."""
    M = max_norm_xcorr(X, max_lag)
    n = len(ids)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            same = sha[i] == sha[j]
            if same or M[i, j] >= threshold:
                pairs.append(dict(a=ids[i], b=ids[j], max_xcorr=float(M[i, j]), identical_sha=same))
    pairs_df = pd.DataFrame(pairs, columns=["a", "b", "max_xcorr", "identical_sha"])
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    idx = {s: k for k, s in enumerate(ids)}
    for a, b in zip(pairs_df["a"], pairs_df["b"]):
        parent[find(idx[a])] = find(idx[b])
    groups = {s: f"g{find(idx[s]):04d}" for s in ids}
    return pairs_df, groups, M

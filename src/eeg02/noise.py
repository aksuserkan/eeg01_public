"""D3 noise robustness: per-sample white Gaussian noise added to the RAW (cropped) signal.

sigma^2 = P_signal / 10^(SNR/10), P_signal = mean(x^2) of the raw cropped segment.
Realization seed = stable hash(seg_id) + s, so every method and every fold sees the exact same noise sample
for a given (seg_id, SNR, s). After noise, the usual preprocessing (band-pass) and representation chain apply.
Noise is applied to test segments only (L11); `assert_noise_only_test` enforces it.
"""
from __future__ import annotations

import hashlib

import numpy as np

SNRS_DB = (30, 20, 10)
N_REALIZATIONS = 5


def seg_hash(seg_id: str) -> int:
    """Stable (process-independent) 32-bit hash of seg_id."""
    return int.from_bytes(hashlib.sha256(seg_id.encode("utf-8")).digest()[:4], "little")


def noise_seed(seg_id: str, snr_db: int, s: int) -> int:
    """Protocol: seed = hash(seg_id) + s (SNR-independent: levels share the same unit-variance draw, i.e.
    common random numbers across SNR levels and methods)."""
    return seg_hash(seg_id) + int(s)


def add_awgn(x: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    p_sig = float(np.mean(x ** 2))
    sigma = np.sqrt(p_sig / 10 ** (snr_db / 10))
    return x + np.random.default_rng(seed).normal(0.0, sigma, size=x.shape)


def noisy_signal(seg_id: str, x_raw: np.ndarray, snr_db: int, s: int) -> np.ndarray:
    return add_awgn(x_raw, snr_db, noise_seed(seg_id, snr_db, s))


def subdir(snr_db: int | None, s: int | None = None) -> str:
    """Cache subdirectory: 'clean' or 'snr{db}_s{s}'."""
    return "clean" if snr_db is None else f"snr{int(snr_db)}_s{int(s)}"


def assert_noise_only_test(noisy_ids, split: dict) -> None:
    noisy = set(noisy_ids)
    assert noisy <= set(split["test"]), "noise applied to a non-test segment"
    assert not noisy & (set(split["train"]) | set(split["val"])), "noise reached train/val"

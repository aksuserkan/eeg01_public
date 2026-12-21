"""Baseline B1: STFT log-magnitude spectrogram (Phase 9; parameters fixed a priori, not tuned).

Hann window 256 samples (~1.47 s at 173.61 Hz), hop 32, no padding -> (4096-256)//32+1 = 121 frames.
Magnitude in dB, 0-85 Hz band (bins f_k = k*fs/256 <= 85 Hz -> 126 bins), per-sample min-max -> [0,1],
low frequencies at the bottom, area resize -> 224x224, channel copy -> uint8[224,224,3].
Same interface as the graph representations: transform(x: float[4096]) -> uint8[224,224,3].
"""
from __future__ import annotations

import numpy as np

from .common import area_resize, check_signal, to_uint8_rgb

FS = 173.61
DEFAULT = dict(n_fft=256, hop=32, f_max=85.0, fs=FS)
REL_FLOOR = 1e-10   # dB floor relative to the segment's peak magnitude (keeps transform scale-invariant)


def magnitude(x, p: dict | None = None) -> np.ndarray:
    """|STFT|, shape (n_bins, n_frames); rows = frequency bins 0..f_max (ascending)."""
    p = {**DEFAULT, **(p or {})}
    x = check_signal(x)
    n, h = p["n_fft"], p["hop"]
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::h]            # (n_frames, n_fft)
    spec = np.abs(np.fft.rfft(frames * np.hanning(n + 1)[:-1], axis=1)).T   # periodic Hann; (n_fft//2+1, n_frames)
    k_max = int(np.floor(p["f_max"] * n / p["fs"]))
    return spec[:k_max + 1]


def native(x, p: dict | None = None) -> np.ndarray:
    """Min-max normalized dB spectrogram in [0,1], low frequency at the bottom row."""
    mag = magnitude(x, p)
    peak = mag.max()
    db = 20.0 * np.log10(mag + (REL_FLOOR * peak if peak > 0 else 1e-30))
    lo, hi = db.min(), db.max()
    img = (db - lo) / (hi - lo) if hi > lo else np.zeros_like(db)
    return img[::-1]


def transform(x, p: dict | None = None, size: int = 224) -> np.ndarray:
    return to_uint8_rgb(area_resize(native(x, p), size))


def raw_shape(n: int = 4096, p: dict | None = None) -> tuple:
    p = {**DEFAULT, **(p or {})}
    return (int(np.floor(p["f_max"] * p["n_fft"] / p["fs"])) + 1, (n - p["n_fft"]) // p["hop"] + 1)

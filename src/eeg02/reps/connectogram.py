"""Connectogram (Türker & Aksu 2022; Aksu, Akgül & Dinç 2025, Tablo 1).

Segment başına: tepe |x| ile ölçekle, 2^bit_depth seviyeye nicemle; her pencere ve her jump için, jump ile
altörneklenmiş düğümlere önceki `window_size` düğümden yönlü geçiş sayılır (scale x scale), matris maksimumuna
bölünür (min=0) ve düzleştirilip tek sütun yapılır. Üç jump = R,G,B. Doğal boyut: (scale^2, n_pencere, 3) =
256 x 63 x 3 -> alan örnekleme ile 224 x 224.

Yazarların `gGram` kodundan tek bilinçli sapma: `prev` kopyalanır (orijinalde y'nin görünümüdür, pencereyi
yerinde bozar). Ayrıntı: phases/phase_2.md Raporu.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .common import area_resize, check_signal, to_uint8_rgb

DEFAULT = dict(bit_depth=4, window_size=2, jump=(1, 3, 5), neigh_diff_threshold=-1, win_length=128, hop_length=64)


def quantize(x: np.ndarray, scale: int) -> np.ndarray:
    """[-peak, peak] -> 0..scale-1 (peak = tüm segmentin max|x|); sabit-sıfır segment -> orta seviye."""
    peak = np.abs(x).max()
    if peak == 0:
        return np.full(x.shape, scale // 2, dtype=np.int64)
    return np.minimum(np.floor(scale * (x + peak) / (2 * peak)).astype(np.int64), scale - 1)


def layer_columns(frames: np.ndarray, jump: int, scale: int, ws: int, thr: int) -> np.ndarray:
    """Nicemlenmiş pencereler (n_w, win) -> tek katman, (n_w, scale^2) uint8 (satır-öncelikli kaynak*scale+hedef)."""
    n_w = frames.shape[0]
    base = (np.arange(n_w) * scale * scale)[:, None]
    s = frames[:, ::jump]                                # düğümler
    full = np.concatenate([frames[:, :ws], s], axis=1)   # kuyruk ilk `ws` ham örnekle başlar
    cnt = np.zeros(n_w * scale * scale, dtype=np.int64)
    for j in range(ws):
        src = full[:, j:j + s.shape[1]]
        keep = np.abs(src - s) > thr
        cnt += np.bincount((base + src * scale + s)[keep], minlength=cnt.size)
    m = cnt.reshape(n_w, scale * scale).astype(np.float64)
    mx = m.max(axis=1, keepdims=True)
    m = np.divide(m, mx, out=np.zeros_like(m), where=mx > 0)   # min=0 (gGram ile aynı: m / max)
    return np.floor(m * 255).astype(np.uint8)


def native(x, p: dict | None = None) -> np.ndarray:
    """Ham (yeniden boyutlandırılmamış) uint8 Connectogram, şekil (scale^2, n_pencere, len(jump))."""
    p = {**DEFAULT, **(p or {})}
    scale, ws, thr = 2 ** p["bit_depth"], p["window_size"], p["neigh_diff_threshold"]
    y = quantize(check_signal(x), scale)
    frames = sliding_window_view(y, p["win_length"])[::p["hop_length"]]   # (N-wl)//hop+1 tam pencere
    return np.stack([layer_columns(frames, j, scale, ws, thr).T for j in p["jump"]], axis=2)


def transform(x, p: dict | None = None, size: int = 224) -> np.ndarray:
    nat = native(x, p).astype(np.float64) / 255.0
    img = np.stack([area_resize(nat[:, :, L], size) for L in range(nat.shape[2])], axis=2)
    return to_uint8_rgb(img)


def raw_shape(n: int = 4096, p: dict | None = None) -> tuple:
    p = {**DEFAULT, **(p or {})}
    return (2 ** (2 * p["bit_depth"]), (n - p["win_length"]) // p["hop_length"] + 1, len(p["jump"]))

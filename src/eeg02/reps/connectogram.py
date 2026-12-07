"""Connectogram (Türker & Aksu 2022; Aksu, Akgül & Dinç 2025, Tablo 1).

Segment başına: tepe |x| ile ölçekle, 2^bit_depth seviyeye nicemle; her pencere ve her jump için, jump ile
altörneklenmiş düğümlere önceki `window_size` düğümden yönlü geçiş sayılır (scale x scale), matris maksimumuna
bölünür (min=0) ve düzleştirilip tek sütun yapılır. Üç jump = R,G,B. Doğal boyut: (scale^2, n_pencere, 3) =
256 x 63 x 3 -> alan örnekleme ile 224 x 224.

Sürümler (Faz 9 §0, karar (a)):
- v2 (varsayılan, `gGram_compat=True`): yazarların `gGram` koduyla birebir. Orijinalde `prev = y[:windowSize]` y'nin
  *görünümüdür*; kaydırma yazmaları pencerenin ilk `windowSize` örneğini yerinde değiştirir. Bu (i) ilk düğümlerin
  okunan değerini (k*jump < windowSize) ve (ii) bir sonraki katmanın (jump) başlangıç durumunu etkiler. Etki yalnız
  bu birkaç değerdedir; aşağıda analitik olarak, vektörize biçimde yeniden üretilir.
- v1 (`gGram_compat=False`): `prev` kopyalanır (Faz 2–8 sonuçları; `connectogram_v1` etiketi).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .common import area_resize, check_signal, to_uint8_rgb

DEFAULT = dict(bit_depth=4, window_size=2, jump=(1, 3, 5), neigh_diff_threshold=-1, win_length=128, hop_length=64,
               gGram_compat=True)


def quantize(x: np.ndarray, scale: int) -> np.ndarray:
    """[-peak, peak] -> 0..scale-1 (peak = tüm segmentin max|x|); sabit-sıfır segment -> orta seviye."""
    peak = np.abs(x).max()
    if peak == 0:
        return np.full(x.shape, scale // 2, dtype=np.int64)
    return np.minimum(np.floor(scale * (x + peak) / (2 * peak)).astype(np.int64), scale - 1)


def _alias_sequence(frames: np.ndarray, state: np.ndarray, jump: int, ws: int) -> tuple[np.ndarray, np.ndarray]:
    """gGram'ın görünüm (alias) semantiği. `state` = katman başında y[:ws] (önceki katmanlarca değiştirilmiş olabilir).

    prev, y[:ws]'nin görünümü olduğundan her adımdan sonra y[:ws] = full[k+1 : k+1+ws] olur (kaydırmalı yazmaç).
    k. düğüm y[k*jump]'tan okunur; k*jump < ws ise bu, o anki prev[k*jump] = full[k + k*jump] değeridir.
    Dönüş: (full = [başlangıç prev, düğümler], katman sonu y[:ws]).
    """
    s = frames[:, ::jump]
    full = np.concatenate([state, s], axis=1)
    k = 0
    while k * jump < ws and k < s.shape[1]:
        full[:, ws + k] = full[:, k + k * jump]
        k += 1
    n = s.shape[1]
    return full, full[:, n:n + ws].copy()


def layer_columns(frames: np.ndarray, jump: int, scale: int, ws: int, thr: int,
                  full: np.ndarray | None = None) -> np.ndarray:
    """Nicemlenmiş pencereler (n_w, win) -> tek katman, (n_w, scale^2) uint8 (satır-öncelikli kaynak*scale+hedef).

    `full` verilmezse v1 (kopya) dizisi kullanılır: [y[:ws], y[::jump]].
    """
    n_w = frames.shape[0]
    base = (np.arange(n_w) * scale * scale)[:, None]
    if full is None:
        full = np.concatenate([frames[:, :ws], frames[:, ::jump]], axis=1)   # kuyruk ilk `ws` ham örnekle başlar
    s = full[:, ws:]                                     # düğümler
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
    if not p["gGram_compat"]:
        return np.stack([layer_columns(frames, j, scale, ws, thr).T for j in p["jump"]], axis=2)
    # gGram'da kaydırma eşik koşulunun içindedir; thr < 0 iken her adımda yapılır (protokol: thr = -1).
    if thr >= 0:
        raise NotImplementedError("gGram_compat requires neigh_diff_threshold < 0")
    state, layers = frames[:, :ws].copy(), []
    for j in p["jump"]:                                  # katmanlar sırayla: y[:ws] bir sonrakine taşınır
        full, state = _alias_sequence(frames, state, j, ws)
        layers.append(layer_columns(frames, j, scale, ws, thr, full=full).T)
    return np.stack(layers, axis=2)


def transform(x, p: dict | None = None, size: int = 224) -> np.ndarray:
    nat = native(x, p).astype(np.float64) / 255.0
    img = np.stack([area_resize(nat[:, :, L], size) for L in range(nat.shape[2])], axis=2)
    return to_uint8_rgb(img)


def raw_shape(n: int = 4096, p: dict | None = None) -> tuple:
    p = {**DEFAULT, **(p or {})}
    return (2 ** (2 * p["bit_depth"]), (n - p["win_length"]) // p["hop_length"] + 1, len(p["jump"]))

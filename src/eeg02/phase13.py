"""Phase 13: validation-only sensitivity / ablation of representation parameters (equal budget K = 7 per method).

Candidate table (docs/reports/preregistration_phase13.md §3). c0 = frozen default (reuses Phase 9 `fixed`-arm runs
and caches), c6 = common factor "no band-pass filter". Every candidate is fold-independent, so one clean cache per
candidate: cache/p13_{method}_{cid}/clean/; runs: runs/{P}/p13_{method}_{cid}/rep{r}_fold{k}[_t{t}].
"""
from __future__ import annotations

import numpy as np
import ts2vg
from scipy.spatial.distance import cdist

from .reps import connectogram, rp, stft
from .reps import _visibility as vis
from .reps.common import area_matrix, area_resize, check_signal, normalize_by_max, to_uint8_rgb

METHODS = ["connectogram", "nvg", "hvg", "rp", "stft", "resnet1d"]
N_CAND = 7
NOFILTER = dict(filter=False)

_VG = [dict(window=w, scaling=s) for w in ("whole", "win128") for s in ("max", "raw", "log")]
CANDIDATES: dict[str, list[dict]] = {
    "connectogram": [dict(jump=j, win_length=w, hop_length=w // 2) for j in ((1, 3, 5), (1,)) for w in (128, 64, 256)],
    "nvg": [dict(v) for v in _VG],
    "hvg": [dict(v) for v in _VG],
    "rp": [dict(tau=1, recurrence_rate=0.10, mode="binary"), dict(tau=2, recurrence_rate=0.10, mode="binary"),
           dict(tau=4, recurrence_rate=0.10, mode="binary"), dict(tau=1, recurrence_rate=0.05, mode="binary"),
           dict(tau=1, recurrence_rate=0.20, mode="binary"), dict(tau=1, mode="continuous")],
    "stft": [dict(n_fft=n, scaling=s) for s in ("db", "linear") for n in (256, 128, 512)],
    "resnet1d": [dict(stem_kernel=k, norm=s) for s in ("z", "maxabs") for k in (7, 15, 31)],
}
for _m in METHODS:   # c6: frozen parameters, filter off
    CANDIDATES[_m] = [dict(c, filter=True) for c in CANDIDATES[_m]] + [dict(CANDIDATES[_m][0], filter=False)]
    assert len(CANDIDATES[_m]) == N_CAND
CIDS = [f"c{i}" for i in range(N_CAND)]

LABELS = {
    "connectogram": ["multi 128/64 (frozen)", "multi 64/32", "multi 256/128", "single 128/64", "single 64/32",
                     "single 256/128", "no filter"],
    "nvg": ["whole, /max (frozen)", "whole, raw", "whole, log", "win128, /max", "win128, raw", "win128, log",
            "no filter"],
    "rp": ["tau1 RR10 bin (frozen)", "tau2", "tau4", "RR5", "RR20", "continuous", "no filter"],
    "stft": ["256 dB (frozen)", "128 dB", "512 dB", "256 linear", "128 linear", "512 linear", "no filter"],
    "resnet1d": ["k7 z (frozen)", "k15 z", "k31 z", "k7 max-abs", "k15 max-abs", "k31 max-abs", "no filter"],
}
LABELS["hvg"] = LABELS["nvg"]
FACTOR = {  # which factor a candidate varies relative to c0 (for the one-variable ablation tables)
    "connectogram": ["frozen", "window", "window", "scale", "scale+window", "scale+window", "filter"],
    "nvg": ["frozen", "scaling", "scaling", "window", "window+scaling", "window+scaling", "filter"],
    "rp": ["frozen", "tau", "tau", "RR", "RR", "binary/continuous", "filter"],
    "stft": ["frozen", "window", "window", "scaling", "window+scaling", "window+scaling", "filter"],
    "resnet1d": ["frozen", "kernel", "kernel", "norm", "kernel+norm", "kernel+norm", "filter"],
}
FACTOR["hvg"] = FACTOR["nvg"]


def run_name(method: str, cid: str) -> str:
    """c0 -> the Phase 9 directory name (reuse); others -> p13_{method}_{cid}."""
    return method if cid == "c0" else f"p13_{method}_{cid}"


def params(method: str, cid: str) -> dict:
    return CANDIDATES[method][CIDS.index(cid)]


def parse_run_name(name: str) -> tuple[str, str] | None:
    if not name.startswith("p13_"):
        return None
    m, cid = name[4:].rsplit("_", 1)
    assert m in CANDIDATES and cid in CIDS, name
    return m, cid


# ------------------------------------------------------------------ image transforms
def _vg_scale(d: np.ndarray, cells: float, scaling: str) -> np.ndarray:
    if scaling == "max":
        return normalize_by_max(d)
    if scaling == "raw":
        return d
    if scaling == "log":
        c = d * cells
        mx = c.max()
        return np.log1p(c) / np.log1p(mx) if mx > 0 else c
    raise ValueError(scaling)


def _window_adjacency(w: np.ndarray, kind: str) -> np.ndarray:
    cls = {"nvg": ts2vg.NaturalVG, "hvg": ts2vg.HorizontalVG}[kind]
    e = np.asarray(cls(directed=None, weighted=None).build(np.array(w, dtype=np.float64)).edges, dtype=np.int64).reshape(-1, 2)
    a = np.zeros((w.size, w.size))
    a[e[:, 0], e[:, 1]] = 1.0
    a[e[:, 1], e[:, 0]] = 1.0
    return a


def vg_windowed_density(x: np.ndarray, kind: str, win: int = 128, hop: int = 64, block: int = 16) -> np.ndarray:
    """Per-window VG -> (block x block) mean-pooled densities -> time-ordered square grid (empty cells 0)."""
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    k = win // block
    blocks = np.stack([_window_adjacency(f, kind).reshape(block, k, block, k).mean(axis=(1, 3)) for f in frames])
    side = int(np.ceil(np.sqrt(len(blocks))))
    grid = np.zeros((side * side, block, block))
    grid[:len(blocks)] = blocks
    return grid.reshape(side, side, block, block).transpose(0, 2, 1, 3).reshape(side * block, side * block)


def vg_image(x: np.ndarray, kind: str, window: str, scaling: str, size: int = 224) -> np.ndarray:
    x = check_signal(x)
    if window == "whole":
        a = vis.adjacency(x, kind)
        p = area_matrix(a.shape[0], size)
        d = np.asarray(((p @ a) @ p.T).todense())
        cells = (a.shape[0] / size) ** 2
        return to_uint8_rgb(_vg_scale(d, cells, scaling))
    assert window == "win128"
    d = vg_windowed_density(x, kind)
    return to_uint8_rgb(area_resize(_vg_scale(d, (128 / 16) ** 2, scaling), size))


def rp_image(x: np.ndarray, tau: int, mode: str, recurrence_rate: float | None = None, size: int = 224) -> np.ndarray:
    if mode == "binary":
        return rp.transform(x, dict(m=3, tau=tau, recurrence_rate=recurrence_rate), size)
    v = rp.embed(check_signal(x), 3, tau)
    D = cdist(v, v)
    mx = D.max()
    c = (1.0 - D / mx) if mx > 0 else np.ones_like(D)
    a = area_matrix(c.shape[0], size).astype(np.float32)
    pooled = (a @ c.astype(np.float32)) @ a.T
    return to_uint8_rgb(normalize_by_max(pooled.astype(np.float64)))


def stft_image(x: np.ndarray, n_fft: int, scaling: str, size: int = 224) -> np.ndarray:
    p = dict(n_fft=n_fft)
    if scaling == "db":
        return stft.transform(x, p, size)
    mag = stft.magnitude(x, p)
    lo, hi = mag.min(), mag.max()
    img = (mag - lo) / (hi - lo) if hi > lo else np.zeros_like(mag)
    return to_uint8_rgb(area_resize(img[::-1], size))


def transform(method: str, cid: str, x: np.ndarray) -> np.ndarray:
    """Image candidate transform of an (already preprocessed or, for filter=False, raw cropped) signal."""
    p = params(method, cid)
    if method == "connectogram":
        img = connectogram.transform(x, dict(jump=p["jump"], win_length=p["win_length"], hop_length=p["hop_length"]))
        return np.repeat(img, 3, axis=2) if img.shape[2] == 1 else img   # single scale: channel copy
    if method in ("nvg", "hvg"):
        return vg_image(x, method, p["window"], p["scaling"])
    if method == "rp":
        return rp_image(x, p["tau"], p["mode"], p.get("recurrence_rate"))
    if method == "stft":
        return stft_image(x, p["n_fft"], p["scaling"])
    raise ValueError(method)


def raw_shape(method: str, cid: str, n: int = 4096) -> tuple:
    p = params(method, cid)
    if method == "connectogram":
        return connectogram.raw_shape(n, dict(jump=p["jump"], win_length=p["win_length"], hop_length=p["hop_length"]))
    if method in ("nvg", "hvg"):
        return (n, n) if p["window"] == "whole" else ((n - 128) // 64 + 1, 128, 128)
    if method == "rp":
        k = n - 2 * p["tau"]
        return (k, k)
    if method == "stft":
        return stft.raw_shape(n, dict(n_fft=p["n_fft"]))
    return (n,)


# ------------------------------------------------------------------ 1D-ResNet signal spec
DEFAULT_SIGNAL = dict(filter=True, norm="z", stem_kernel=7)


def signal_spec(method: str) -> dict:
    """Input / stem settings of a raw-signal method name ('resnet1d' or 'p13_resnet1d_cX')."""
    pr = parse_run_name(method)
    if pr is None:
        return dict(DEFAULT_SIGNAL)
    m, cid = pr
    assert m == "resnet1d"
    p = params(m, cid)
    return dict(filter=p["filter"], norm=p["norm"], stem_kernel=p["stem_kernel"])


def is_signal_method(method: str) -> bool:
    return method == "resnet1d" or method.startswith("p13_resnet1d_")


def maxabs(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.abs(x).max(-1, keepdims=True)
    return np.divide(x, m, out=np.zeros_like(x), where=m > 0)

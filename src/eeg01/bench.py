"""D2 transform benchmark: single-core CPU, perf_counter_ns, 10 warm-up + 100 timed, median + IQR.

Stage 1 = signal -> graph/matrix (raw representation); stage 2 = matrix -> 224x224x3 uint8.
Call set_single_core() before importing numpy-heavy work (the script does it before imports).
"""
from __future__ import annotations

import io
import time
import tracemalloc

import numpy as np
import scipy.sparse as sp
from PIL import Image

from .reps import connectogram, nvg, hvg, rp, stft
from .reps import _visibility as vis
from .reps.common import area_matrix, area_resize, check_signal, normalize_by_max, to_uint8_rgb


def set_single_core() -> None:
    import os
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


# --- per-method stage functions (same math as reps/*.transform, split in two) -------------------------------
def _vis_stage1(kind):
    return lambda x: vis.adjacency(check_signal(x), kind)


def _vis_stage2(a):
    p = area_matrix(a.shape[0], 224)
    return to_uint8_rgb(normalize_by_max(np.asarray(((p @ a) @ p.T).todense())))


def _rp_stage1(x):
    return rp.recurrence(x)


def _rp_stage2(r):
    a = area_matrix(r.shape[0], 224).astype(np.float32)
    return to_uint8_rgb(normalize_by_max(((a @ r.astype(np.float32)) @ a.T).astype(np.float64)))


def _con_stage1(x):
    return connectogram.native(x)


def _con_stage2(nat):
    nat = nat.astype(np.float64) / 255.0
    return to_uint8_rgb(np.stack([area_resize(nat[:, :, L], 224) for L in range(nat.shape[2])], axis=2))


def _stft_stage1(x):
    return stft.native(x)


def _stft_stage2(img01):
    return to_uint8_rgb(area_resize(img01, 224))


def _z_stage1(x):
    from .models_1d import zscore
    return zscore(check_signal(x)).astype(np.float32)


def _z_stage2(z):
    return z[None, None, :]   # [1,1,4096] network input (no image)


STAGES = {
    "connectogram": (_con_stage1, _con_stage2),
    "nvg": (_vis_stage1("nvg"), _vis_stage2),
    "hvg": (_vis_stage1("hvg"), _vis_stage2),
    "rp": (_rp_stage1, _rp_stage2),
    "stft": (_stft_stage1, _stft_stage2),
    "resnet1d": (_z_stage1, _z_stage2),   # "transform" of the raw-signal baseline = per-sample z-score
}


def raw_nbytes(method: str, raw) -> dict:
    """Memory of the raw representation: as produced (in-memory) and as a dense array of the same shape."""
    if sp.issparse(raw):
        sparse = raw.data.nbytes + raw.indices.nbytes + raw.indptr.nbytes
        return dict(raw_shape="x".join(map(str, raw.shape)), raw_bytes_native=sparse,
                    raw_bytes_dense_bool=raw.shape[0] * raw.shape[1], raw_nnz=int(raw.nnz))
    return dict(raw_shape="x".join(map(str, raw.shape)), raw_bytes_native=raw.nbytes,
                raw_bytes_dense_bool=int(np.prod(raw.shape)), raw_nnz=int(np.count_nonzero(raw)))


def time_method(method: str, warm: list[np.ndarray], meas: list[np.ndarray]) -> dict:
    s1, s2 = STAGES[method]
    for x in warm:
        s2(s1(x))
    t1, t2, tt = [], [], []
    for x in meas:
        a = time.perf_counter_ns(); raw = s1(x)
        b = time.perf_counter_ns(); s2(raw)
        c = time.perf_counter_ns()
        t1.append((b - a) / 1e6); t2.append((c - b) / 1e6); tt.append((c - a) / 1e6)
    out = {}
    for name, v in (("stage1_graph_ms", t1), ("stage2_resize_ms", t2), ("total_ms", tt)):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        out |= {f"{name}_median": med, f"{name}_iqr": q3 - q1, f"{name}_q1": q1, f"{name}_q3": q3}
    return out


def peak_ram(method: str, x: np.ndarray, n: int = 10) -> float:
    """Median peak traced Python/NumPy/SciPy allocation (MB) over n runs of the full transform.
    Note: tracemalloc does not see native allocations inside ts2vg (C); see report."""
    s1, s2 = STAGES[method]
    peaks = []
    for _ in range(n):
        tracemalloc.start()
        s2(s1(x))
        peaks.append(tracemalloc.get_traced_memory()[1] / 2**20)
        tracemalloc.stop()
    return float(np.median(peaks))


def png_bytes(img: np.ndarray) -> int:
    buf = io.BytesIO()
    Image.fromarray(img, "RGB").save(buf, format="PNG")
    return buf.tell()


# --- pure NumPy NVG reference (implementation-language comparison to ts2vg's C code) -----------------------
def nvg_numpy_edges(x: np.ndarray) -> set[tuple[int, int]]:
    """O(N^2) vectorised NVG: j visible from i iff slope(i,j) > max_{i<k<j} slope(i,k)."""
    n = x.size
    edges = []
    for i in range(n - 1):
        s = (x[i + 1:] - x[i]) / np.arange(1, n - i)
        cm = np.maximum.accumulate(s)
        vis_ = np.empty(s.size, bool); vis_[0] = True; vis_[1:] = s[1:] > cm[:-1]
        edges.append(np.stack([np.full(vis_.sum(), i), i + 1 + np.flatnonzero(vis_)], 1))
    return {tuple(e) for e in np.concatenate(edges).tolist()}


def ts2vg_nvg_edges(x: np.ndarray) -> set[tuple[int, int]]:
    import ts2vg
    return {tuple(sorted(e)) for e in ts2vg.NaturalVG().build(x).edges}

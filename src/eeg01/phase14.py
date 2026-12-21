"""Phase 14: structural-stability metrics (A) and online training-noise augmentation (B).

Pre-registration: docs/reports/preregistration_phase14.md. Structure metrics compare the noisy and the clean version of
the same segment at the raw-structure level (graph, recurrence set, transition counts, spectrum, signal) and at the
224x224 image level (1 - SSIM, normalized Frobenius).
"""
from __future__ import annotations

import hashlib

import numpy as np
import ts2vg
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.distance import cdist, pdist
from scipy.stats import wasserstein_distance

from .models_1d import zscore
from .noise import (BAND_CENTERS_HZ, BAND_REALIZATIONS, FS, N_REALIZATIONS, TYPES, band_seed, measured_snr_db,
                    scale_to_snr, seg_hash, type_seed)
from .reps import connectogram, rp, stft

PRIMARY = {"connectogram": "js_transition", "nvg": "edge_change_ratio", "hvg": "edge_change_ratio",
           "rp": "rp_jaccard", "stft": "logspec_rms_db", "resnet1d": "z_rel_dist"}


# ------------------------------------------------------------------ image metrics
def ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5, L: float = 255.0) -> float:
    """Mean SSIM of two grayscale images (Gaussian window, K1 = 0.01, K2 = 0.03)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    f = lambda z: gaussian_filter(z, sigma, mode="reflect", truncate=3.5)  # noqa: E731
    ma, mb = f(a), f(b)
    va, vb, cov = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def image_change(ic: np.ndarray, inn: np.ndarray) -> dict:
    """ic, inn: uint8 (224,224,3)."""
    g = lambda z: z.astype(np.float64).mean(axis=2)  # noqa: E731
    fc, fn = ic.astype(np.float64), inn.astype(np.float64)
    nc = np.linalg.norm(fc)
    return dict(img_1m_ssim=1.0 - ssim(g(ic), g(inn)),
                img_frob=float(np.linalg.norm(fn - fc) / nc) if nc > 0 else np.nan)


# ------------------------------------------------------------------ raw structures
def vg_edges(x: np.ndarray, kind: str) -> np.ndarray:
    """Sorted unique undirected edge codes i*N + j (i < j)."""
    cls = {"nvg": ts2vg.NaturalVG, "hvg": ts2vg.HorizontalVG}[kind]
    e = np.asarray(cls(directed=None, weighted=None).build(np.array(x, np.float64)).edges, np.int64).reshape(-1, 2)
    lo, hi = e.min(1), e.max(1)
    return np.unique(lo * x.size + hi)


def rp_structure(x: np.ndarray, m: int = 3, tau: int = 1, rr: float = 0.10) -> tuple[np.ndarray, float]:
    v = rp.embed(x, m, tau)
    eps = float(np.quantile(pdist(v), rr))
    return cdist(v, v) <= eps, eps


def conn_distribution(x: np.ndarray) -> np.ndarray:
    """Native Connectogram (per-window max-normalized transition counts) summed over windows: (3 jumps, 256)."""
    nat = connectogram.native(x).astype(np.float64)     # (256, n_windows, 3)
    d = nat.sum(axis=1).T
    s = d.sum(axis=1, keepdims=True)
    return np.divide(d, s, out=np.zeros_like(d), where=s > 0)


def js_div(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0)))  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def stft_db(x: np.ndarray) -> np.ndarray:
    mag = stft.magnitude(x)
    peak = mag.max()
    return 20.0 * np.log10(mag + (stft.REL_FLOOR * peak if peak > 0 else 1e-30))


def structures(x: np.ndarray, methods=("connectogram", "nvg", "hvg", "rp", "stft", "resnet1d")) -> dict:
    """Raw structures of a preprocessed signal."""
    out = {}
    if "connectogram" in methods:
        out["connectogram"] = dict(dist=conn_distribution(x), q=connectogram.quantize(x, 16))
    for k in ("nvg", "hvg"):
        if k in methods:
            e = vg_edges(x, k)
            out[k] = dict(edges=e, deg=np.bincount(np.concatenate([e // x.size, e % x.size]), minlength=x.size))
    if "rp" in methods:
        r, eps = rp_structure(x)
        out["rp"] = dict(r=r, eps=eps)
    if "stft" in methods:
        out["stft"] = dict(db=stft_db(x))
    if "resnet1d" in methods:
        out["resnet1d"] = dict(z=zscore(x))
    return out


def structure_change(sc: dict, sn: dict) -> dict:
    """Per-method raw-structure change between clean (sc) and noisy (sn) structures."""
    out = {}
    if "connectogram" in sc:
        c, n = sc["connectogram"], sn["connectogram"]
        out["connectogram"] = dict(js_transition=float(np.mean([js_div(c["dist"][j], n["dist"][j]) for j in range(3)])),
                                   quant_level_change=float(np.mean(c["q"] != n["q"])))
    for k in ("nvg", "hvg"):
        if k in sc:
            ec, en = sc[k]["edges"], sn[k]["edges"]
            union = np.union1d(ec, en).size
            out[k] = dict(edge_change_ratio=float(np.setxor1d(ec, en, assume_unique=True).size / union),
                          degree_w1=float(wasserstein_distance(sc[k]["deg"], sn[k]["deg"])))
    if "rp" in sc:
        rc, rn = sc["rp"]["r"], sn["rp"]["r"]
        nd = rc.shape[0]                                  # diagonal is always recurrent: excluded
        inter = int(np.count_nonzero(rc & rn)) - nd
        union = int(np.count_nonzero(rc | rn)) - nd
        out["rp"] = dict(rp_jaccard=1.0 - inter / union if union > 0 else 0.0,
                         rp_rel_eps_change=abs(sn["rp"]["eps"] - sc["rp"]["eps"]) / sc["rp"]["eps"],
                         rr_diff=float((np.count_nonzero(rn) - np.count_nonzero(rc)) / (nd * nd - nd)))
    if "stft" in sc:
        out["stft"] = dict(logspec_rms_db=float(np.sqrt(np.mean((sn["stft"]["db"] - sc["stft"]["db"]) ** 2))))
    if "resnet1d" in sc:
        zc, zn = sc["resnet1d"]["z"], sn["resnet1d"]["z"]
        out["resnet1d"] = dict(z_rel_dist=float(np.linalg.norm(zn - zc) / np.linalg.norm(zc)))
    return out


# ------------------------------------------------------------------ part B: online training noise
TRAIN_P = 0.5
TRAIN_BAND = (0.5, 80.0)
TRAIN_SNR = (5.0, 35.0)
MIN_RATIO = 1.25


def train_seed(seg_id: str, epoch: int, fold_tag: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seg_id}|{epoch}|{fold_tag}".encode("utf-8")).digest()[:8], "little")


def train_noise_draw(seg_id: str, epoch: int, fold_tag: str) -> dict | None:
    """Deterministic draw: None (clean this epoch) or dict(f1, f2, snr, seed)."""
    seed = train_seed(seg_id, epoch, fold_tag)
    rng = np.random.default_rng(seed)
    if rng.random() >= TRAIN_P:
        return None
    f1, f2 = np.sort(np.exp(rng.uniform(np.log(TRAIN_BAND[0]), np.log(TRAIN_BAND[1]), 2)))
    if f2 / f1 < MIN_RATIO:
        f2 = min(TRAIN_BAND[1], MIN_RATIO * f1)
    return dict(f1=float(f1), f2=float(f2), snr=float(rng.uniform(*TRAIN_SNR)), seed=seed, rng_state=rng)


def train_noisy_signal(seg_id: str, x_raw: np.ndarray, epoch: int, fold_tag: str, fs: float = FS) -> np.ndarray | None:
    d = train_noise_draw(seg_id, epoch, fold_tag)
    if d is None:
        return None
    sos = butter(4, (d["f1"], d["f2"]), btype="bandpass", fs=fs, output="sos")
    n = sosfiltfilt(sos, d["rng_state"].standard_normal(len(x_raw)))
    y = np.asarray(x_raw, np.float64) + scale_to_snr(x_raw, n, d["snr"])
    assert abs(measured_snr_db(x_raw, y) - d["snr"]) <= 0.1
    return y


def test_seed_set(seg_ids) -> set[int]:
    """Every seed used by a test-time generator (D3 AWGN, Phase 12 types, Phase 14 band sweep)."""
    out = set()
    for s_id in seg_ids:
        out |= {seg_hash(s_id) + s for s in range(N_REALIZATIONS)}
        out |= {type_seed(s_id, k, s) for k in TYPES for s in range(N_REALIZATIONS)}
        out |= {band_seed(s_id, fc, s) for fc in BAND_CENTERS_HZ for s in range(BAND_REALIZATIONS)}
    return out


def _aug_job(args):
    """Worker: (method_base, seg_id, x_raw, epoch, fold_tag, cfg) -> (seg_id, input array or None)."""
    m, sid, x_raw, epoch, fold_tag, cfg = args
    from .data import preprocess
    y = train_noisy_signal(sid, x_raw, epoch, fold_tag)
    if y is None:
        return sid, None
    xp = preprocess(y, cfg)
    if m == "resnet1d":
        return sid, zscore(xp).astype(np.float32)
    from .reps import transform
    return sid, transform(m, xp)

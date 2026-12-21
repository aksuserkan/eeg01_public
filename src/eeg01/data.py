"""Bonn yükleyici, meta tablosu ve ortak ön işleme."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .config import data_root

# Zip'ler macOS artıkları ("._Z001.txt") içerir ve N kümesi ".TXT" uzantılıdır.
_SEG_RE = re.compile(r"^([ZONFS])(\d{3})\.txt$", re.IGNORECASE)


def raw_dir(cfg: dict) -> Path:
    return data_root(cfg) / "bonn" / "raw"


def list_segments(cfg: dict) -> list[tuple[str, str, Path]]:
    """[(seg_id, set, path)] — küme sırası cfg'deki sets, sonra numara."""
    out = []
    for s in cfg["data"]["sets"]:
        for p in sorted((raw_dir(cfg) / s).iterdir()):
            m = _SEG_RE.match(p.name)
            if m and m.group(1).upper() == s:
                out.append((f"{s}{m.group(2)}", s, p))
    return out


def load_raw(path: Path) -> np.ndarray:
    """Tam ham dosya (4097 örnek olabilir)."""
    return np.loadtxt(path, dtype=np.float64)


def crop(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) < n:
        raise ValueError(f"segment too short: {len(x)} < {n}")
    return x[:n]


def preprocess(x: np.ndarray, cfg: dict) -> np.ndarray:
    """0.5–85 Hz Butterworth bant geçiren, sıfır-fazlı (sosfiltfilt). Örnek başına, tüm yöntemlerde aynı."""
    lo, hi = cfg["preprocess"]["bandpass_hz"]
    sos = butter(cfg["preprocess"]["order"], [lo, hi], btype="bandpass", fs=cfg["data"]["fs"], output="sos")
    return sosfiltfilt(sos, x)


def build_meta(cfg: dict) -> pd.DataFrame:
    rows = []
    for seg_id, s, p in list_segments(cfg):
        x = load_raw(p)
        rows.append(
            dict(
                seg_id=seg_id,
                set=s,
                file=p.name,
                n_raw=len(x),
                class3=cfg["data"]["labels"]["P3"][s],
                class2=cfg["data"]["labels"]["P2"].get(s, pd.NA),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
        )
    df = pd.DataFrame(rows)
    df["class2"] = df["class2"].astype("Int64")
    return df


def load_signals(cfg: dict, seg_ids: list[str] | None = None, preprocessed: bool = False) -> tuple[list[str], np.ndarray]:
    """(seg_ids, X[n,4096]); ham (kırpılmış) ya da ön işlenmiş."""
    n = cfg["data"]["n_samples"]
    segs = {sid: p for sid, _, p in list_segments(cfg)}
    ids = seg_ids if seg_ids is not None else list(segs)
    X = np.stack([crop(load_raw(segs[i]), n) for i in ids])
    if preprocessed:
        X = np.stack([preprocess(x, cfg) for x in X])
    return ids, X

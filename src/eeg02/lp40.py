"""40 Hz low-pass control (docs/reports/preregistration_lp40.md): run/cache name 'lp40_{method}'."""
from __future__ import annotations

import copy

PREFIX = "lp40_"
BAND_HZ = [0.5, 40.0]
METHODS = ["connectogram", "nvg", "hvg", "rp", "stft", "resnet1d"]


def is_lp40(name: str) -> bool:
    return name.startswith(PREFIX)


def lp40_cfg(cfg: dict) -> dict:
    """Copy of the config whose only difference is the band-pass 0.5-40 Hz."""
    c = copy.deepcopy(cfg)
    c["preprocess"]["bandpass_hz"] = list(BAND_HZ)
    return c


def transform(method: str, x):
    """Image of an already 0.5-40 Hz filtered signal (STFT: bins up to 40 Hz only)."""
    from .reps import IMAGE_METHODS
    if method == "stft":
        return IMAGE_METHODS["stft"].transform(x, dict(f_max=BAND_HZ[1]))
    return IMAGE_METHODS[method].transform(x)

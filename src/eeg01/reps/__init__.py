"""Four graph representations + the STFT baseline image. Interface: transform(x: float[4096]) -> uint8[224,224,3]."""
from . import connectogram, hvg, nvg, rp, stft

METHODS = {"connectogram": connectogram, "nvg": nvg, "hvg": hvg, "rp": rp}   # the compared representations
BASELINE_IMAGES = {"stft": stft}                                              # Phase 9 baseline B1
IMAGE_METHODS = {**METHODS, **BASELINE_IMAGES}


def transform(method: str, x):
    return IMAGE_METHODS[method].transform(x)

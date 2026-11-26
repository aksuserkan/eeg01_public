"""Dört temsil. Arayüz: transform(x: float[4096]) -> uint8[224,224,3]."""
from . import connectogram, hvg, nvg, rp

METHODS = {"connectogram": connectogram, "nvg": nvg, "hvg": hvg, "rp": rp}


def transform(method: str, x):
    return METHODS[method].transform(x)

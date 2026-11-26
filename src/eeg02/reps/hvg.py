"""Horizontal Visibility Graph (ts2vg.HorizontalVG): tüm segment, yönsüz, ağırlıksız -> 224x224."""
from . import _visibility as _v


def transform(x, size: int = 224):
    return _v.transform(x, "hvg", size)


raw_shape = _v.raw_shape

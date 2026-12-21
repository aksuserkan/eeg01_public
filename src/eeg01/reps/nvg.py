"""Natural Visibility Graph (ts2vg.NaturalVG): tüm segment, yönsüz, ağırlıksız -> 224x224 (alan havuzlama).

Yoğunluk görüntüsü örnek başına maksimuma bölünür (grafın kendisi afin dönüşümlere değişmezdir)."""
from . import _visibility as _v


def transform(x, size: int = 224):
    return _v.transform(x, "nvg", size)


raw_shape = _v.raw_shape

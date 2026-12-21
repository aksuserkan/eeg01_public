"""Faz 2 çıktıları: örnek görüntü figürü (4 yöntem x 3 sınıf), ham çıktı boyut tablosu, Connectogram sapma ölçümü.

Örnek segmentler a priori kuralla seçilir (her sınıfın en düşük numaralı segmenti: Z001, N001, S001);
sınıf veya test performansına bakılmaz. Eğitim/önbellek üretimi değildir.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.data import crop, list_segments, load_raw, preprocess  # noqa: E402
from eeg01.reps import METHODS, connectogram  # noqa: E402

ORIGINAL = Path("/mnt/data/yedek/Dropbox_2025_10_08/Python/graph/graphGramSlice.py")
EXAMPLES = [("Healthy (Z001)", "Z001"), ("Interictal (N001)", "N001"), ("Ictal (S001)", "S001")]


def main() -> None:
    cfg = load_config()
    root = data_root(cfg)
    docs = docs_root(cfg)
    (docs / "figures").mkdir(exist_ok=True)
    (docs / "results").mkdir(exist_ok=True)
    segs = {sid: p for sid, _, p in list_segments(cfg)}
    n = cfg["data"]["n_samples"]
    load = lambda sid: preprocess(crop(load_raw(segs[sid]), n), cfg)  # noqa: E731

    # --- figür
    fig, ax = plt.subplots(4, 3, figsize=(7.5, 10))
    for j, (title, sid) in enumerate(EXAMPLES):
        x = load(sid)
        for i, (name, mod) in enumerate(METHODS.items()):
            ax[i, j].imshow(mod.transform(x))
            ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(title, fontsize=9)
            if j == 0:
                ax[i, j].set_ylabel({"connectogram": "Connectogram", "nvg": "NVG", "hvg": "HVG", "rp": "RP"}[name])
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(docs / "figures" / f"rep_examples.{ext}", dpi=300)

    # --- ham çıktı boyutları
    rows = []
    for name, mod in METHODS.items():
        shp = mod.raw_shape(n)
        raw_px = int(np.prod(shp))
        rows.append(dict(method=name, raw_shape="x".join(map(str, shp)), raw_elements=raw_px,
                         raw_bytes_uint8=raw_px, final_shape="224x224x3", final_bytes=224 * 224 * 3))
    pd.DataFrame(rows).to_csv(docs / "results" / "rep_raw_sizes.csv", index=False)

    # --- Connectogram: yazarların gGram kodu ile sapma (500 segment; yalnızca sinyal, etiket yok)
    spec = importlib.util.spec_from_file_location("gGramSlice", ORIGINAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d_mean, d_cols = [], []
    for sid in segs:
        x = load(sid)
        ref = mod.gGram(x.copy(), jump=[1, 3, 5], n_time=0, scale=16, windowSize=2, neighDiffThreshold=-1,
                        win_length=128, hop_length=64).astype(int)
        ours = connectogram.native(x).astype(int)
        d = np.abs(ref - ours)
        d_mean.append(d.mean() / 255)
        d_cols.append(d.any(axis=0).mean())
    out = dict(n_segments=len(segs), mean_abs_diff_median=float(np.median(d_mean)), mean_abs_diff_max=float(np.max(d_mean)),
              frac_columns_changed_median=float(np.median(d_cols)), identical_segments=int(sum(m == 0 for m in d_mean)))
    (docs / "results" / "connectogram_vs_gGram.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(rows).to_string(index=False)); print(out)


if __name__ == "__main__":
    main()

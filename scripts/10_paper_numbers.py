"""Phase 7: derived numbers cited in the paper that were not yet stored in results/.

Read-only over existing predictions (no training, no new noise). Writes:
  results/d3_confusion.csv   pooled confusion counts and row-normalised rates per protocol x method x SNR
                             (clean OOF + noisy test predictions, all 3 repeats x 5 folds x 5 realizations pooled)
"""
from __future__ import annotations

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
import pandas as pd  # noqa: E402

from eeg02.config import data_root, load_config  # noqa: E402

cfg = load_config()
root = data_root(cfg)
meta = pd.read_csv(root / "bonn" / "meta.csv")
METHODS = ["connectogram", "nvg", "hvg", "rp"]
rows = []
for proto, ycol, k in [("P3", "class3", 3), ("P2", "class2", 2)]:
    y = meta.dropna(subset=[ycol]).set_index("seg_id")[ycol].astype(int)
    for m in METHODS:
        parts = []
        for d in sorted((root / "runs" / proto / m).glob("rep*_fold*")):
            p = pd.read_csv(d / "d3_pred.csv")
            parts.append(p)
        p = pd.concat(parts, ignore_index=True)
        p["y_true"] = p["seg_id"].map(y)
        assert p["y_true"].notna().all()
        for snr, g in p.groupby("snr"):
            for t in range(k):
                gt = g[g["y_true"] == t]
                for q in range(k):
                    n = int((gt["y_pred"] == q).sum())
                    rows.append(dict(protocol=proto, method=m, snr=str(snr), true=t, pred=q,
                                     count=n, rate=n / len(gt)))
out = pd.DataFrame(rows)
out.to_csv(root / "results" / "d3_confusion.csv", index=False)
print(out[(out.snr.isin(["clean", "10"])) & (out.protocol == "P3") & (out.pred == 0)].to_string())

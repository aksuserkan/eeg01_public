"""meta.csv + L9 duplikat QC. Çıktı: bonn/meta.csv, bonn/qc/{duplicates.csv,groups.csv,summary.json}."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01.config import data_root, load_config  # noqa: E402
from eeg01.data import build_meta, load_signals  # noqa: E402
from eeg01.qc import find_duplicates  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = data_root(cfg) / "bonn"
    (root / "qc").mkdir(parents=True, exist_ok=True)
    meta = build_meta(cfg)
    meta.to_csv(root / "meta.csv", index=False)
    print(meta.groupby("set").agg(n=("seg_id", "size"), n_raw=("n_raw", lambda s: sorted(set(s)))))
    ids, X = load_signals(cfg)  # ham, 4096'ya kırpılmış
    thr = cfg["qc"]["dup_xcorr_threshold"]
    pairs, groups, M = find_duplicates(ids, X, meta["sha256"].tolist(), thr)
    pairs.to_csv(root / "qc" / "duplicates.csv", index=False)
    pd.Series(groups, name="group").rename_axis("seg_id").reset_index().to_csv(root / "qc" / "groups.csv", index=False)
    iu = M[~pd.isna(M)]
    off = [M[i, j] for i in range(len(ids)) for j in range(i + 1, len(ids))]
    summary = dict(n_segments=len(ids), threshold=thr, n_duplicate_pairs=len(pairs),
                   n_nonsingleton_groups=int(pd.Series(groups).value_counts().gt(1).sum()),
                   max_offdiag_xcorr=float(max(off)), top5_pairs=pairs.sort_values("max_xcorr", ascending=False).head(5).to_dict("records"))
    # her halde en yüksek 5 çifti göster (eşik altı olsa da)
    import numpy as np
    order = np.argsort(off)[::-1][:5]
    pr = [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]
    summary["top5_overall"] = [dict(a=pr[o][0], b=pr[o][1], max_xcorr=float(off[o])) for o in order]
    (root / "qc" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

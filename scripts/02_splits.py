"""Bölmeleri üretir ve dondurur: splits/{P3,P2}/rep{r}_fold{k}.json.

--groups none|qc : none = düz StratifiedKFold (todo.md §3); qc = bonn/qc/groups.csv'deki yakın-duplikat
grupları aynı fold'a zorlanır (StratifiedGroupKFold). Mevcut dosyayı asla ezmez; farklıysa hata verir.
"""
from __future__ import annotations

import argparse
import json
import stat
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01.config import data_root, load_config  # noqa: E402
from eeg01.splits import assert_no_leak, make_protocol_splits, split_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", choices=["none", "qc"], required=True)
    a = ap.parse_args()
    cfg = load_config()
    root = data_root(cfg) / "bonn"
    meta = pd.read_csv(root / "meta.csv")
    meta["class2"] = meta["class2"].astype("Int64")
    groups = None
    if a.groups == "qc":
        g = pd.read_csv(root / "qc" / "groups.csv")
        groups = dict(zip(g["seg_id"], g["group"]))
    sc = cfg["splits"]
    for protocol in ("P3", "P2"):
        for rep in sc["repeats"]:
            for sp in make_protocol_splits(meta, protocol, rep, sc["n_folds"], sc["val_fraction"], groups):
                assert_no_leak(sp, groups)
                p = split_path(cfg, protocol, rep, sp["fold"])
                p.parent.mkdir(parents=True, exist_ok=True)
                txt = json.dumps(sp, indent=1)
                if p.exists():
                    assert p.read_text() == txt, f"frozen split differs: {p}"
                    continue
                p.write_text(txt)
                p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print("splits frozen under", data_root(cfg) / "splits")


if __name__ == "__main__":
    main()

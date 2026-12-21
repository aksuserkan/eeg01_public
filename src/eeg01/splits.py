"""Bölmeler: önce böl, sonra türet (L1, L2). Ham veriden bir kez üretilir ve dondurulur."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from .config import data_root


def protocol_frame(meta: pd.DataFrame, protocol: str) -> tuple[pd.DataFrame, str]:
    col = {"P3": "class3", "P2": "class2"}[protocol]
    df = meta.dropna(subset=[col]).reset_index(drop=True)
    return df, col


def _grouped(groups: pd.Series) -> bool:
    return groups.nunique() < len(groups)


def make_protocol_splits(meta: pd.DataFrame, protocol: str, rep: int, n_folds: int, val_fraction: float,
                         groups: dict[str, str] | None = None) -> list[dict]:
    """Bir tekrar için n_folds bölme. Duplikat grupları varsa aynı fold'a zorlanır (StratifiedGroupKFold)."""
    df, col = protocol_frame(meta, protocol)
    ids = df["seg_id"].to_numpy()
    y = df[col].astype(int).to_numpy()
    g = pd.Series([groups[s] for s in ids]) if groups else pd.Series(ids)
    grouped = _grouped(g)
    if grouped:
        outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=rep).split(ids, y, g)
    else:
        outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=rep).split(ids, y)
    out = []
    for k, (tr, te) in enumerate(outer):
        if grouped:
            k_in = round(1 / val_fraction)  # ~%15
            inner = StratifiedGroupKFold(n_splits=k_in, shuffle=True, random_state=rep)
            tr_i, va_i = next(inner.split(ids[tr], y[tr], g.to_numpy()[tr]))
        else:
            tr_i, va_i = train_test_split(np.arange(len(tr)), test_size=val_fraction, stratify=y[tr], random_state=rep)
        train, val, test = ids[tr][tr_i], ids[tr][va_i], ids[te]
        out.append(dict(protocol=protocol, rep=rep, fold=k, split_seed=rep, grouped=bool(grouped),
                        train=sorted(train.tolist()), val=sorted(val.tolist()), test=sorted(test.tolist())))
    return out


def assert_no_leak(split: dict, groups: dict[str, str] | None = None) -> None:
    tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])
    assert not (tr & va), "train/val seg_id kesişimi boş değil"
    assert not (tr & te), "train/test seg_id kesişimi boş değil"
    assert not (va & te), "val/test seg_id kesişimi boş değil"
    if groups:
        gt = {groups[s] for s in te}
        assert not (gt & {groups[s] for s in tr | va}), "duplikat grubu fold'lara bölünmüş"


def split_path(cfg: dict, protocol: str, rep: int, fold: int) -> Path:
    return data_root(cfg) / "splits" / protocol / f"rep{rep}_fold{fold}.json"


def load_split(cfg: dict, protocol: str, rep: int, fold: int) -> dict:
    return json.loads(split_path(cfg, protocol, rep, fold).read_text())

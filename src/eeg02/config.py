"""Config yükleme. Yollar configs/common.yaml'dan gelir; EEG02_CODE_ROOT, EEG02_DATA_ROOT ve EEG02_DOCS_ROOT ezer."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

_CODE_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else _CODE_ROOT / "configs" / "common.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env = os.environ.get("EEG02_DATA_ROOT")
    if env:
        cfg["paths"]["data_root"] = env
    env_code = os.environ.get("EEG02_CODE_ROOT")
    if env_code:
        cfg["paths"]["code_root"] = env_code
    env_docs = os.environ.get("EEG02_DOCS_ROOT")
    if env_docs:
        cfg["paths"]["docs_root"] = env_docs
    return cfg


def data_root(cfg: dict) -> Path:
    return Path(cfg["paths"]["data_root"])


def docs_root(cfg: dict) -> Path:
    """Reports, results/, figures/ and the paper live here (inside the code repo), not under data_root."""
    return Path(cfg["paths"].get("docs_root") or _CODE_ROOT / "docs")

"""Phase 9 helpers: arms (fixed / lr_tuned), run lookup, paired segment bootstrap, variance components."""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

from .config import docs_root
from .splits import load_split
from .train import run_dir

REPS_M = ["connectogram", "nvg", "hvg", "rp"]
BASES = ["stft", "resnet1d"]
METHODS = REPS_M + BASES
LABEL = {"connectogram": "Connectogram", "nvg": "NVG", "hvg": "HVG", "rp": "RP", "stft": "STFT+ResNet18",
         "resnet1d": "1D-ResNet", "amplitude_lr": "Amplitude-LR"}
ARMS = ["fixed", "lr_tuned"]
SEEDS = (0, 1, 2)
PAIRS = list(combinations(METHODS, 2))


def load_selection(cfg: dict) -> dict:
    sel = json.loads((docs_root(cfg) / "results" / "lr_selection.json").read_text())
    return {(c["protocol"], c["method"], c["rep"], c["fold"], c["t"]): c["selected_lr"] for c in sel["cells"]}


def arm_lr(cfg: dict, sel: dict, arm: str, P: str, m: str, r: int, k: int, t: int) -> float:
    return cfg["train"]["lr"] if arm == "fixed" else sel[(P, m, r, k, t)]


def arm_dir(cfg, sel, arm, P, m, r, k, t):
    return run_dir(cfg, P, m, r, k, arm_lr(cfg, sel, arm, P, m, r, k, t), t)


def split_folds(cfg: dict) -> list[tuple[int, int]]:
    return [(r, k) for r in cfg["splits"]["repeats"] for k in range(cfg["splits"]["n_folds"])]


def nb_ratio(cfg: dict, P: str) -> float:
    """Nadeau-Bengio n_test / n_train (outer training part = train + val), mean over the 15 splits (as Phase 6)."""
    rr = [len(sp["test"]) / (len(sp["train"]) + len(sp["val"]))
          for sp in (load_split(cfg, P, r, k) for r, k in split_folds(cfg))]
    return float(np.mean(rr))


# ------------------------------------------------------------------ bootstrap
def macro_f1_batch(y: np.ndarray, p: np.ndarray, n_classes: int) -> np.ndarray:
    """Row-wise macro-F1 for (B, n) label arrays (zero_division = 0, all classes in `labels`)."""
    f = np.zeros(y.shape[0])
    for c in range(n_classes):
        yt, yp = y == c, p == c
        tp = (yt & yp).sum(1); fp = (~yt & yp).sum(1); fn = (yt & ~yp).sum(1)
        den = 2 * tp + fp + fn
        f += np.divide(2 * tp, den, out=np.zeros(len(den)), where=den > 0)
    return f / n_classes


def bootstrap_f1(folds: list[dict], n_classes: int, B: int = 10_000, seed: int = 0) -> dict[str, np.ndarray]:
    """folds: per split-fold {'y': (n,), 'pred': {method: (n_seeds, n)}} with identical segment order.
    Returns {method: (B,) mean over split-folds of seed-averaged macro-F1}; indices shared by all methods/seeds."""
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for f in folds:
        n = len(f["y"])
        idx = rng.integers(0, n, size=(B, n))
        yb = f["y"][idx]
        for m, P in f["pred"].items():
            v = np.mean([macro_f1_batch(yb, s[idx], n_classes) for s in P], axis=0)
            out[m] = out.get(m, 0) + v / len(folds)
    return out


def percentile_ci(v: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ------------------------------------------------------------------ variance components
def variance_components(df: pd.DataFrame, col: str) -> dict:
    """One-way random effects: groups = split-folds (rep, fold), replicates = training seeds t."""
    g = df.groupby(["rep", "fold"])[col]
    means, n_t = g.mean(), int(g.size().iloc[0])
    G = len(means)
    ms_b = n_t * ((means - means.mean()) ** 2).sum() / (G - 1)
    ms_w = ((df[col] - df.set_index(["rep", "fold"]).index.map(means)) ** 2).sum() / (G * (n_t - 1))
    var_split = max(0.0, (ms_b - ms_w) / n_t)
    tot = var_split + ms_w
    return dict(var_split=float(var_split), var_seed=float(ms_w), sd_split=float(np.sqrt(var_split)),
                sd_seed=float(np.sqrt(ms_w)), frac_split=float(var_split / tot) if tot > 0 else np.nan,
                ms_between=float(ms_b), ms_within=float(ms_w), n_groups=G, n_seeds=n_t)

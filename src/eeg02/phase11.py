"""Phase 11 helpers: weighted (bootstrap) metrics, grouped resampling, calibration, NB CI and TOST.

Pre-registration: docs/reports/preregistration_phase11.md. Metric definitions match eeg02.eval.fold_metrics
(sklearn) when all weights are 1; tests/test_phase11.py checks this.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

METRICS_P3 = ["macro_f1", "accuracy", "ictal_recall", "balanced_acc", "kappa"]
METRICS_P2 = METRICS_P3 + ["roc_auc"]


# ------------------------------------------------------------------ weighted metrics
def weighted_confusion(w: np.ndarray, y: np.ndarray, p: np.ndarray, n_classes: int) -> np.ndarray:
    """w: (B, n) non-negative segment weights; y, p: (n,) labels. Returns (B, C, C) counts [true, pred]."""
    code = np.asarray(y) * n_classes + np.asarray(p)
    onehot = np.zeros((code.size, n_classes * n_classes))
    onehot[np.arange(code.size), code] = 1.0
    return (np.atleast_2d(w) @ onehot).reshape(-1, n_classes, n_classes)


def metrics_from_confusion(cm: np.ndarray, ictal: int) -> dict[str, np.ndarray]:
    """cm: (B, C, C). Macro-F1 over all C classes (zero_division 0, as fold_metrics); balanced accuracy over classes
    present in y_true (as sklearn); Cohen's kappa; accuracy; recall of the ictal class (0 if absent)."""
    tot = cm.sum((1, 2))
    tp = np.diagonal(cm, axis1=1, axis2=2)
    sup = cm.sum(2)          # true counts
    pred = cm.sum(1)         # predicted counts
    den = sup + pred
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    rec = np.divide(tp, sup, out=np.full_like(tp, np.nan), where=sup > 0)
    po = tp.sum(1) / tot
    pe = (sup * pred).sum(1) / tot ** 2
    kappa = np.divide(po - pe, 1 - pe, out=np.zeros_like(po), where=(1 - pe) > 0)
    return dict(macro_f1=f1.mean(1), accuracy=po, ictal_recall=np.nan_to_num(rec[:, ictal], nan=0.0),
                balanced_acc=np.nanmean(rec, 1), kappa=kappa)


def weighted_auc(w: np.ndarray, y: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Weighted ROC-AUC for binary y (pairs weighted by w_i * w_j; ties count 1/2). w: (B, n)."""
    y = np.asarray(y).astype(bool)
    s_pos, s_neg = score[y], score[~y]
    K = (s_pos[:, None] > s_neg[None, :]) + 0.5 * (s_pos[:, None] == s_neg[None, :])
    w = np.atleast_2d(w)
    wp, wn = w[:, y], w[:, ~y]
    num = np.einsum("bi,ij,bj->b", wp, K, wn)
    den = wp.sum(1) * wn.sum(1)
    return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)


def run_metrics(w: np.ndarray, y: np.ndarray, p: np.ndarray, prob_pos: np.ndarray | None, protocol: str
                ) -> dict[str, np.ndarray]:
    C = 3 if protocol == "P3" else 2
    out = metrics_from_confusion(weighted_confusion(w, y, p, C), ictal=C - 1)
    if protocol == "P2":
        out["roc_auc"] = weighted_auc(w, y, prob_pos)
    return out


# ------------------------------------------------------------------ grouped bootstrap
def cluster_index(seg_ids: list[str], groups: dict[str, str]) -> np.ndarray:
    """Map each segment to a 0..G-1 cluster index (its near-duplicate group; singletons are their own group)."""
    labels = [groups.get(s, s) for s in seg_ids]
    uniq = {g: i for i, g in enumerate(dict.fromkeys(labels))}
    return np.array([uniq[g] for g in labels])


def grouped_weights(rng: np.random.Generator, clusters: np.ndarray, B: int) -> np.ndarray:
    """Cluster bootstrap: draw G clusters with replacement; each segment gets the count of its cluster. (B, n)."""
    G = int(clusters.max()) + 1
    counts = rng.multinomial(G, np.full(G, 1.0 / G), size=B)
    return counts[:, clusters].astype(float)


# ------------------------------------------------------------------ Nadeau-Bengio CI and TOST
def corrected_ci(d: np.ndarray, ratio: float, alpha: float = 0.05) -> tuple[float, float]:
    d = np.asarray(d, float)
    n = d.size
    se = np.sqrt((1.0 / n + ratio) * d.var(ddof=1))
    h = stats.t.ppf(1 - alpha / 2, n - 1) * se
    return float(d.mean() - h), float(d.mean() + h)


def corrected_tost(d: np.ndarray, ratio: float, margin: float) -> dict:
    """Two one-sided corrected t-tests, H0: mean <= -margin and H0: mean >= +margin. p_tost = max(p_lo, p_hi)."""
    d = np.asarray(d, float)
    n = d.size
    se = np.sqrt((1.0 / n + ratio) * d.var(ddof=1))
    if se == 0:
        inside = abs(d.mean()) < margin
        return dict(t_lo=np.inf, t_hi=-np.inf, p_lo=0.0 if inside else 1.0, p_hi=0.0 if inside else 1.0,
                    p_tost=0.0 if inside else 1.0)
    t_lo = (d.mean() + margin) / se
    t_hi = (d.mean() - margin) / se
    p_lo = float(stats.t.sf(t_lo, n - 1))
    p_hi = float(stats.t.cdf(t_hi, n - 1))
    return dict(t_lo=float(t_lo), t_hi=float(t_hi), p_lo=p_lo, p_hi=p_hi, p_tost=max(p_lo, p_hi))


# ------------------------------------------------------------------ calibration
def brier_multiclass(prob: np.ndarray, y: np.ndarray) -> float:
    """Mean over samples of sum_c (p_c - 1[y=c])^2. prob: (n, C)."""
    onehot = np.eye(prob.shape[1])[np.asarray(y)]
    return float(((prob - onehot) ** 2).sum(1).mean())


def ece(prob: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error on the top-class confidence, equal-width bins on [0, 1]."""
    conf = prob.max(1)
    correct = (prob.argmax(1) == np.asarray(y)).astype(float)
    b = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    tot = 0.0
    for i in range(n_bins):
        m = b == i
        if m.any():
            tot += m.sum() * abs(correct[m].mean() - conf[m].mean())
    return float(tot / len(conf))


def reliability_bins(prob: np.ndarray, y: np.ndarray, n_bins: int = 15) -> list[dict]:
    conf = prob.max(1)
    correct = (prob.argmax(1) == np.asarray(y)).astype(float)
    b = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    return [dict(bin=i, lo=i / n_bins, hi=(i + 1) / n_bins, n=int((b == i).sum()),
                 conf=float(conf[b == i].mean()) if (b == i).any() else np.nan,
                 acc=float(correct[b == i].mean()) if (b == i).any() else np.nan) for i in range(n_bins)]

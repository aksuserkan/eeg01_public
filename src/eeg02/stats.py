"""Statistical comparison of methods (D1/D3).

- corrected_resampled_ttest: corrected repeated k-fold t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004).
- holm: Holm-Bonferroni step-down adjustment.
- mcnemar_exact: exact (binomial) McNemar test on paired per-segment correctness.
- friedman_posthoc: Friedman test over blocks (runs) + Nemenyi critical difference + Holm-adjusted z post-hoc
  (Demsar 2006).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

# Studentized range / sqrt(2) for alpha=0.05 (Demsar 2006, Table 5a), k = 2..10.
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def corrected_resampled_ttest(a: np.ndarray, b: np.ndarray, test_train_ratio: float) -> dict:
    """Paired corrected t-test for r x k CV scores.

    t = mean(d) / sqrt((1/n + n_test/n_train) * var(d)), df = n - 1, where n = r*k paired runs.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    n = d.size
    assert n >= 2 and np.asarray(a).shape == np.asarray(b).shape
    mean, var = d.mean(), d.var(ddof=1)
    if var == 0:
        t = 0.0 if mean == 0 else np.sign(mean) * np.inf
    else:
        t = mean / np.sqrt((1.0 / n + test_train_ratio) * var)
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return dict(mean_diff=mean, std_diff=np.sqrt(var), t=t, df=n - 1, p=float(p))


def holm(p: np.ndarray | list[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact two-sided McNemar test. b = A right & B wrong, c = A wrong & B right."""
    ca, cb = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    assert ca.shape == cb.shape
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return dict(b=b, c=c, p=p)


def friedman_posthoc(scores: pd.DataFrame, alpha: float = 0.05) -> tuple[dict, pd.DataFrame, pd.Series]:
    """scores: rows = blocks (runs), columns = methods; higher is better (rank 1 = best).

    Returns (friedman summary incl. Nemenyi CD, pairwise Holm post-hoc table, average ranks).
    """
    k, N = scores.shape[1], scores.shape[0]
    ranks = scores.rank(axis=1, ascending=False, method="average")
    avg = ranks.mean(axis=0)
    chi2, p = stats.friedmanchisquare(*[scores[c].to_numpy() for c in scores.columns])
    # Iman-Davenport F correction
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) != chi2 else np.inf
    p_ff = float(stats.f.sf(ff, k - 1, (k - 1) * (N - 1)))
    se = np.sqrt(k * (k + 1) / (6.0 * N))
    cd = NEMENYI_Q05[k] * se if alpha == 0.05 else np.nan
    rows = []
    for a, b in combinations(scores.columns, 2):
        z = (avg[a] - avg[b]) / se
        rows.append(dict(method_a=a, method_b=b, rank_a=avg[a], rank_b=avg[b], rank_diff=avg[a] - avg[b], z=z,
                         p=float(2 * stats.norm.sf(abs(z))), nemenyi_sig=bool(abs(avg[a] - avg[b]) > cd)))
    ph = pd.DataFrame(rows)
    ph["p_holm"] = holm(ph["p"].to_numpy())
    summ = dict(k=k, N=N, chi2=float(chi2), p=float(p), iman_davenport_F=float(ff), p_iman_davenport=p_ff,
                nemenyi_cd=float(cd), alpha=alpha)
    return summ, ph, avg

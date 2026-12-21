"""Phase 11 helpers: weighted metrics equal sklearn at unit weights; weights = duplicated samples; TOST, ECE."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from eeg01.eval import fold_metrics
from eeg01.phase11 import (brier_multiclass, cluster_index, corrected_ci, corrected_tost, ece, grouped_weights,
                           run_metrics)
from eeg01.stats import corrected_resampled_ttest


@pytest.mark.parametrize("P,C", [("P3", 3), ("P2", 2)])
def test_unit_weights_match_fold_metrics(P, C):
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, C, 60)
        p = np.where(rng.random(60) < 0.7, y, rng.integers(0, C, 60))
        s = rng.random(60)
        ref = fold_metrics(y, p, s, P)
        got = run_metrics(np.ones((1, 60)), y, p, s, P)
        for k, v in got.items():
            assert v[0] == pytest.approx(ref[k], abs=1e-12), k


def test_integer_weights_equal_duplication():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 40); p = rng.integers(0, 2, 40); s = rng.random(40)
    w = rng.integers(0, 3, 40).astype(float)
    w[np.where(y == 1)[0][0]] = 1; w[np.where(y == 0)[0][0]] = 1
    rep = np.repeat(np.arange(40), w.astype(int))
    ref = fold_metrics(y[rep], p[rep], s[rep], "P2")
    got = run_metrics(w[None], y, p, s, "P2")
    for k in ("macro_f1", "accuracy", "kappa", "balanced_acc", "roc_auc"):
        assert got[k][0] == pytest.approx(ref[k], abs=1e-12), k
    assert roc_auc_score(y[rep], s[rep]) == pytest.approx(got["roc_auc"][0])


def test_grouped_weights_keep_groups_together():
    ids = ["a", "b", "c", "d", "e"]
    cl = cluster_index(ids, {"b": "g1", "d": "g1"})
    assert cl[1] == cl[3] and len(set(cl)) == 4
    w = grouped_weights(np.random.default_rng(0), cl, 500)
    assert (w[:, 1] == w[:, 3]).all()
    # one column per cluster: counts of the 4 clusters sum to G = 4 draws in every replicate
    assert (w[:, [0, 1, 2, 4]].sum(1) == 4).all()


def test_tost_and_ci_consistent():
    rng = np.random.default_rng(2)
    d = rng.normal(0.001, 0.004, 15)
    lo90, hi90 = corrected_ci(d, 0.25, alpha=0.10)
    r = corrected_tost(d, 0.25, 0.02)
    assert (r["p_tost"] < 0.05) == (lo90 > -0.02 and hi90 < 0.02)
    lo, hi = corrected_ci(d, 0.25)
    t = corrected_resampled_ttest(d, np.zeros(15), 0.25)
    assert (t["p"] < 0.05) == (lo > 0 or hi < 0)


def test_calibration_basics():
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    assert brier_multiclass(perfect, y) == 0 and ece(perfect, y) == 0
    flat = np.full((4, 3), 1 / 3)
    assert brier_multiclass(flat, y) == pytest.approx(2 / 3)
    assert ece(flat, y) == pytest.approx(abs(0.5 - 1 / 3))  # argmax -> class 0, 2 of 4 correct

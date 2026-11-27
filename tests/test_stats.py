import numpy as np
import pandas as pd
import pytest
from scipy import stats

from eeg02.stats import corrected_resampled_ttest, friedman_posthoc, holm, mcnemar_exact


def test_corrected_ttest_matches_formula_and_is_conservative():
    rng = np.random.default_rng(0)
    a = rng.normal(0.9, 0.02, 15)
    b = a - rng.normal(0.01, 0.01, 15)
    r = corrected_resampled_ttest(a, b, 0.25)
    d = a - b
    t = d.mean() / np.sqrt((1 / 15 + 0.25) * d.var(ddof=1))
    assert r["t"] == pytest.approx(t)
    assert r["df"] == 14
    naive = stats.ttest_rel(a, b).pvalue
    assert r["p"] > naive  # correction inflates variance -> larger p


def test_corrected_ttest_zero_variance():
    a = np.ones(15)
    assert corrected_resampled_ttest(a, a, 0.25)["p"] == 1.0


def test_holm_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert np.all(holm([0.9, 0.8]) <= 1.0)


def test_mcnemar_exact():
    ca = np.array([1] * 10 + [0] * 2 + [1] * 50, bool)
    cb = np.array([0] * 10 + [1] * 2 + [1] * 50, bool)
    r = mcnemar_exact(ca, cb)
    assert (r["b"], r["c"]) == (10, 2)
    assert r["p"] == pytest.approx(stats.binomtest(10, 12, 0.5).pvalue)
    assert mcnemar_exact(ca, ca)["p"] == 1.0


def test_friedman_ranks_and_cd():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.01, (15, 1))
    s = pd.DataFrame(base + np.array([0.95, 0.92, 0.90, 0.85]) + rng.normal(0, 0.005, (15, 4)),
                     columns=list("ABCD"))
    summ, ph, avg = friedman_posthoc(s)
    assert avg["A"] < avg["D"]
    assert summ["nemenyi_cd"] == pytest.approx(2.569 * np.sqrt(4 * 5 / (6 * 15)))
    assert summ["p"] < 0.05 and len(ph) == 6
    assert (ph["p_holm"] >= ph["p"]).all()

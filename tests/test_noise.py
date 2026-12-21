import numpy as np
import pytest

from eeg01.noise import add_awgn, assert_noise_only_test, noise_seed, noisy_signal, subdir


@pytest.mark.parametrize("snr", [30, 20, 10])
def test_empirical_snr(snr):
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 50.0, 4096)
    y = add_awgn(x, snr, seed=1)
    est = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert abs(est - snr) < 0.3


def test_deterministic_and_distinct():
    x = np.sin(np.arange(4096) / 10.0)
    a = noisy_signal("S001", x, 20, 0)
    assert np.array_equal(a, noisy_signal("S001", x, 20, 0))
    assert not np.array_equal(a, noisy_signal("S001", x, 20, 1))
    assert not np.array_equal(a, noisy_signal("S002", x, 20, 0))
    assert noise_seed("Z001", 10, 3) == noise_seed("Z001", 10, 3)


def test_subdir():
    assert subdir(None) == "clean" and subdir(10, 4) == "snr10_s4"


def test_assert_noise_only_test():
    sp = dict(train=["A", "B"], val=["C"], test=["D", "E"])
    assert_noise_only_test(["D"], sp)
    with pytest.raises(AssertionError):
        assert_noise_only_test(["D", "A"], sp)


# ---------------------------------------------------------------- Phase 12 (D3c)
from scipy.signal import welch  # noqa: E402

from eeg01.noise import (FS, TYPES, parse_subdir, perturbation, perturbed_signal, measured_snr_db,  # noqa: E402
                         raw_perturbation, spectral_peak_hz, type_seed, type_subdir)


def _eeg_like(seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, 1, 4096)) * 3 + 40.0  # non-zero mean, red spectrum


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("snr", [30, 20, 10])
def test_types_exact_snr(kind, snr):
    x = _eeg_like()
    for s in range(3):
        y = perturbed_signal("S001", x, kind, snr, s)
        assert abs(measured_snr_db(x, y) - snr) < 1e-9


@pytest.mark.parametrize("kind", TYPES)
def test_types_seed_rule_and_crn(kind):
    x = _eeg_like()
    assert type_seed("S001", kind, 2) == type_seed("S001", kind, 0) + 2
    a = perturbation("S001", x, kind, 20, 0)
    assert np.array_equal(a, perturbation("S001", x, kind, 20, 0))      # deterministic
    assert not np.array_equal(a, perturbation("S001", x, kind, 20, 1))  # realizations differ
    assert not np.array_equal(a, perturbation("S002", x, kind, 20, 0))  # segments differ
    b = perturbation("S001", x, kind, 10, 0)                            # same shape across SNR (CRN)
    assert np.allclose(b / np.linalg.norm(b), a / np.linalg.norm(a))
    assert np.isfinite(a).all()


def test_type_seeds_distinct_across_types():
    assert len({type_seed("Z001", k, 0) for k in TYPES}) == len(TYPES)


def test_powerline_peak_at_50hz():
    for s in range(5):
        n = raw_perturbation("powerline", 4096, type_seed("S001", "powerline", s))
        assert abs(spectral_peak_hz(n, FS) - 50.0) <= FS / 4096
    assert 50.0 < FS / 2


def _band_fraction(n, lo, hi):
    f, p = welch(n, fs=FS, nperseg=1024)
    return p[(f >= lo) & (f <= hi)].sum() / p.sum()


def test_emg_like_band_and_bursts():
    n = raw_perturbation("emg_like", 4096, type_seed("S001", "emg_like", 0))
    assert _band_fraction(n, 18, 84) > 0.95
    assert (np.abs(n) < 1e-12).mean() > 0.3  # gated: most of the segment is silent at 0.2 bursts/s


def test_eog_like_below_4hz():
    n = raw_perturbation("eog_like", 4096, type_seed("S001", "eog_like", 0))
    assert _band_fraction(n, 0, 4.0) > 0.99


def test_pink_slope():
    n = np.mean([np.abs(np.fft.rfft(raw_perturbation("pink", 4096, s))) ** 2 for s in range(50)], axis=0)
    f = np.fft.rfftfreq(4096, 1 / FS)
    m = (f > 1) & (f < 80)
    slope = np.polyfit(np.log10(f[m]), np.log10(n[m]), 1)[0]
    assert -1.15 < slope < -0.85


def test_type_subdir_roundtrip():
    assert parse_subdir("clean") == (None, None, None)
    assert parse_subdir("snr20_s3") == ("awgn", 20, 3)
    for k in TYPES:
        assert parse_subdir(type_subdir(k, 10, 4)) == (k, 10, 4)


def test_awgn_path_unchanged():
    x = _eeg_like()
    assert np.array_equal(perturbed_signal("S001", x, "awgn", 20, 1), noisy_signal("S001", x, 20, 1))

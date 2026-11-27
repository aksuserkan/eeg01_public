import numpy as np
import pytest

from eeg02.noise import add_awgn, assert_noise_only_test, noise_seed, noisy_signal, subdir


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

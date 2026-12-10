"""Phase 14: band-sweep noise, training noise (determinism, disjoint seeds), structure metrics, SSIM, aug naming."""
import numpy as np
import pytest

from eeg02 import phase14 as p14
from eeg02.noise import (BAND_CENTERS_HZ, band_edges, band_perturbed, band_subdir, measured_snr_db, parse_subdir,
                         perturbed_signal, spectral_peak_hz)
from eeg02.train import base_method, is_signal


@pytest.fixture(scope="module")
def sig():
    rng = np.random.default_rng(1)
    t = np.arange(4096) / 173.61
    return 40 * np.sin(2 * np.pi * 9 * t) + rng.normal(0, 15, 4096)


def test_band_centers():
    assert np.allclose(BAND_CENTERS_HZ, np.round(np.geomspace(1, 80, 8), 2))
    lo, hi = band_edges(80.0)
    assert hi == 85.0 and lo < hi


@pytest.mark.parametrize("fc", [1.0, 12.23, 80.0])
def test_band_noise_snr_and_peak(sig, fc):
    y = band_perturbed("S001", sig, fc, 10, 0)
    assert abs(measured_snr_db(sig, y) - 10) < 0.1
    lo, hi = band_edges(fc)
    assert lo * 0.7 <= spectral_peak_hz(y - sig) <= hi * 1.3
    assert np.array_equal(y, perturbed_signal("S001", sig, f"band{fc:.2f}", 10, 0))
    assert not np.array_equal(y, band_perturbed("S001", sig, fc, 10, 1))


def test_band_subdir_parse():
    assert parse_subdir(band_subdir(1.87, 1)) == ("band1.87", 10, 1)


def test_train_noise_deterministic_and_rate(sig):
    a = p14.train_noisy_signal("Z001", sig, 3, "rep0_fold1")
    b = p14.train_noisy_signal("Z001", sig, 3, "rep0_fold1")
    assert (a is None and b is None) or np.array_equal(a, b)
    draws = [p14.train_noise_draw(f"Z{i:03d}", e, "rep1_fold2") for i in range(1, 101) for e in range(10)]
    rate = np.mean([d is not None for d in draws])
    assert 0.45 < rate < 0.55
    for d in filter(None, draws):
        assert 0.5 <= d["f1"] < d["f2"] <= 80 and 5 <= d["snr"] <= 35
        assert d["f2"] / d["f1"] >= 1.25 - 1e-9 or d["f2"] == 80.0      # pre-registered clamp at 80 Hz


def test_train_noise_snr(sig):
    for e in range(20):
        d = p14.train_noise_draw("N010", e, "rep2_fold0")
        if d is not None:
            y = p14.train_noisy_signal("N010", sig, e, "rep2_fold0")
            assert abs(measured_snr_db(sig, y) - d["snr"]) < 0.1
            break


def test_train_seeds_disjoint_from_test():
    ids = [f"{c}{i:03d}" for c in "ZONFS" for i in range(1, 21)]
    ts = p14.test_seed_set(ids)
    tr = {p14.train_seed(s, e, f"rep{r}_fold{k}") for s in ids for e in range(60) for r in range(3) for k in range(5)}
    assert not ts & tr


def test_structure_change_zero_for_identical(sig):
    s = p14.structures(sig)
    ch = p14.structure_change(s, s)
    for m, d in ch.items():
        for k, v in d.items():
            assert abs(v) < 1e-12, (m, k, v)
    assert set(ch) == set(p14.PRIMARY) and all(p14.PRIMARY[m] in ch[m] for m in ch)


def test_structure_change_positive(sig):
    y = band_perturbed("S001", sig, 42.78, 10, 0)
    ch = p14.structure_change(p14.structures(sig), p14.structures(y))
    for m in ch:
        assert ch[m][p14.PRIMARY[m]] > 0, m
    assert 0 < ch["nvg"]["edge_change_ratio"] <= 1 and 0 < ch["rp"]["rp_jaccard"] <= 1
    assert abs(ch["rp"]["rr_diff"]) < 1e-3          # fixed-RR rule


def test_ssim():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (224, 224, 3)).astype(np.uint8)
    assert p14.ssim(a[:, :, 0], a[:, :, 0]) == pytest.approx(1.0)
    ch = p14.image_change(a, a)
    assert ch["img_1m_ssim"] == pytest.approx(0, abs=1e-12) and ch["img_frob"] == 0
    b = np.clip(a.astype(int) + rng.integers(-40, 40, a.shape), 0, 255).astype(np.uint8)
    assert 0 < p14.image_change(a, b)["img_1m_ssim"] < 1


def test_aug_naming():
    assert base_method("rp_noiseaug") == "rp" and base_method("rp") == "rp"
    assert is_signal("resnet1d_noiseaug") and not is_signal("stft_noiseaug")

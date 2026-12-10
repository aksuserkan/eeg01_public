"""D3 noise robustness: per-sample white Gaussian noise added to the RAW (cropped) signal.

sigma^2 = P_signal / 10^(SNR/10), P_signal = mean(x^2) of the raw cropped segment.
Realization seed = stable hash(seg_id) + s, so every method and every fold sees the exact same noise sample
for a given (seg_id, SNR, s). After noise, the usual preprocessing (band-pass) and representation chain apply.
Noise is applied to test segments only (L11); `assert_noise_only_test` enforces it.
"""
from __future__ import annotations

import hashlib

import numpy as np

SNRS_DB = (30, 20, 10)
N_REALIZATIONS = 5


def seg_hash(seg_id: str) -> int:
    """Stable (process-independent) 32-bit hash of seg_id."""
    return int.from_bytes(hashlib.sha256(seg_id.encode("utf-8")).digest()[:4], "little")


def noise_seed(seg_id: str, snr_db: int, s: int) -> int:
    """Protocol: seed = hash(seg_id) + s (SNR-independent: levels share the same unit-variance draw, i.e.
    common random numbers across SNR levels and methods)."""
    return seg_hash(seg_id) + int(s)


def add_awgn(x: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    p_sig = float(np.mean(x ** 2))
    sigma = np.sqrt(p_sig / 10 ** (snr_db / 10))
    return x + np.random.default_rng(seed).normal(0.0, sigma, size=x.shape)


def noisy_signal(seg_id: str, x_raw: np.ndarray, snr_db: int, s: int) -> np.ndarray:
    return add_awgn(x_raw, snr_db, noise_seed(seg_id, snr_db, s))


def subdir(snr_db: int | None, s: int | None = None) -> str:
    """Cache subdirectory: 'clean' or 'snr{db}_s{s}'."""
    return "clean" if snr_db is None else f"snr{int(snr_db)}_s{int(s)}"


def assert_noise_only_test(noisy_ids, split: dict) -> None:
    noisy = set(noisy_ids)
    assert noisy <= set(split["test"]), "noise applied to a non-test segment"
    assert not noisy & (set(split["train"]) | set(split["val"])), "noise reached train/val"


# ====================================================================== Phase 12 (D3c): coloured noise + artifact-like
# Pre-registration: docs/reports/preregistration_phase12.md. Synthetic stressors, named "-like" (not physiological).
# Every perturbation is scaled on its realised samples so that 10 log10(mean(x^2) / mean(n^2)) == SNR exactly
# (same P_signal definition as D3). Seed = sha256("{seg_id}|{type}")[:4] (little-endian) + s, SNR-independent.
from scipy.signal import butter, sosfiltfilt  # noqa: E402
from scipy.signal.windows import tukey  # noqa: E402

FS = 173.61
TYPES = ("pink", "powerline", "emg_like", "eog_like")
TYPE_PARAMS = {
    "pink": dict(alpha=1.0),
    "powerline": dict(freq_hz=50.0),
    "emg_like": dict(band_hz=(20.0, 80.0), order=4, burst_rate_hz=0.2, burst_s=(0.25, 1.0)),
    "eog_like": dict(event_rate_hz=0.25, event_s=(0.3, 1.0), lowpass_hz=4.0, order=4),
}
SNR_TOL_DB = 0.1


def type_seed(seg_id: str, kind: str, s: int) -> int:
    """Protocol (Phase 12): sha256('{seg_id}|{type}')[:4] little-endian + s."""
    h = hashlib.sha256(f"{seg_id}|{kind}".encode("utf-8")).digest()[:4]
    return int.from_bytes(h, "little") + int(s)


def _n_events(rng: np.random.Generator, rate_hz: float, duration_s: float) -> int:
    return max(1, int(rng.poisson(rate_hz * duration_s)))


def pink_noise(rng: np.random.Generator, size: int, alpha: float = 1.0) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(size))
    f = np.fft.rfftfreq(size)
    spec[0] = 0.0
    spec[1:] /= f[1:] ** (alpha / 2)
    n = np.fft.irfft(spec, size)
    return n - n.mean()


def powerline_noise(rng: np.random.Generator, size: int, fs: float, freq_hz: float = 50.0) -> np.ndarray:
    if not freq_hz < fs / 2:
        raise ValueError(f"{freq_hz} Hz not representable at fs={fs}")
    return np.sin(2 * np.pi * freq_hz * np.arange(size) / fs + rng.uniform(0, 2 * np.pi))


def emg_like_noise(rng: np.random.Generator, size: int, fs: float, band_hz=(20.0, 80.0), order: int = 4,
                   burst_rate_hz: float = 0.2, burst_s=(0.25, 1.0)) -> np.ndarray:
    sos = butter(order, band_hz, btype="bandpass", fs=fs, output="sos")
    carrier = sosfiltfilt(sos, rng.standard_normal(size))
    env = np.zeros(size)
    for _ in range(_n_events(rng, burst_rate_hz, size / fs)):
        L = min(size, max(2, int(round(rng.uniform(*burst_s) * fs))))
        st = int(rng.integers(0, size - L + 1))
        env[st:st + L] = np.maximum(env[st:st + L], tukey(L, 0.5))
    return carrier * env


def eog_like_noise(rng: np.random.Generator, size: int, fs: float, event_rate_hz: float = 0.25,
                   event_s=(0.3, 1.0), lowpass_hz: float = 4.0, order: int = 4) -> np.ndarray:
    n = np.zeros(size)
    for _ in range(_n_events(rng, event_rate_hz, size / fs)):
        L = min(size, max(3, int(round(rng.uniform(*event_s) * fs))))
        st = int(rng.integers(0, size - L + 1))
        n[st:st + L] += np.hanning(L)
    sos = butter(order, lowpass_hz, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, n)


def raw_perturbation(kind: str, size: int, seed: int, fs: float = FS) -> np.ndarray:
    """Unscaled perturbation shape of `size` samples."""
    rng = np.random.default_rng(seed)
    p = TYPE_PARAMS[kind]
    if kind == "pink":
        return pink_noise(rng, size, **p)
    if kind == "powerline":
        return powerline_noise(rng, size, fs, **p)
    if kind == "emg_like":
        return emg_like_noise(rng, size, fs, **p)
    if kind == "eog_like":
        return eog_like_noise(rng, size, fs, **p)
    raise ValueError(f"unknown perturbation type {kind!r}")


def scale_to_snr(x: np.ndarray, n: np.ndarray, snr_db: float) -> np.ndarray:
    """n scaled so that mean(x^2) / mean(n^2) == 10^(snr/10) on these samples (D3 signal-power definition)."""
    pn = float(np.mean(n ** 2))
    if pn <= 0:
        raise ValueError("perturbation has zero power")
    return n * np.sqrt(float(np.mean(np.asarray(x, np.float64) ** 2)) / 10 ** (snr_db / 10) / pn)


def measured_snr_db(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, np.float64)
    return float(10 * np.log10(np.mean(x ** 2) / np.mean((np.asarray(y, np.float64) - x) ** 2)))


def perturbation(seg_id: str, x_raw: np.ndarray, kind: str, snr_db: float, s: int) -> np.ndarray:
    """Scaled perturbation n (x_noisy = x_raw + n)."""
    return scale_to_snr(x_raw, raw_perturbation(kind, len(x_raw), type_seed(seg_id, kind, s)), snr_db)


def perturbed_signal(seg_id: str, x_raw: np.ndarray, kind: str, snr_db: float, s: int) -> np.ndarray:
    """Raw cropped segment + perturbation; the measured SNR is asserted within SNR_TOL_DB."""
    x = np.asarray(x_raw, np.float64)
    if kind == "awgn":
        return noisy_signal(seg_id, x, int(snr_db), s)
    if kind.startswith("band"):                       # Phase 14 band sweep: 'band{fc:.2f}'
        return band_perturbed(seg_id, x, float(kind[4:]), snr_db, s)
    y = x + perturbation(seg_id, x, kind, snr_db, s)
    assert abs(measured_snr_db(x, y) - snr_db) <= SNR_TOL_DB, (seg_id, kind, snr_db, s)
    return y


def spectral_peak_hz(n: np.ndarray, fs: float = FS) -> float:
    mag = np.abs(np.fft.rfft(n - n.mean()))
    mag[0] = 0
    return float(np.fft.rfftfreq(len(n), 1 / fs)[int(mag.argmax())])


def type_subdir(kind: str, snr_db: int, s: int) -> str:
    """Phase 12 cache subdirectory: '{type}_snr{db}_s{s}'."""
    return f"{kind}_snr{int(snr_db)}_s{int(s)}"


def parse_subdir(sub: str) -> tuple[str | None, int | None, int | None]:
    """'clean' -> (None, None, None); 'snr20_s3' -> ('awgn', 20, 3); 'pink_snr20_s3' -> ('pink', 20, 3)."""
    if sub == "clean":
        return None, None, None
    head, real = sub.rsplit("_s", 1)
    kind, db = ("awgn", head) if head.startswith("snr") else head.rsplit("_", 1)
    assert db.startswith("snr"), sub
    return kind, int(db[3:]), int(real)


# ====================================================================== Phase 14 (A): band-sweep noise (analysis stimulus)
# Pre-registration: docs/reports/preregistration_phase14.md A.1. One-octave Gaussian band, SNR exact on realized samples.
BAND_CENTERS_HZ = (1.0, 1.87, 3.5, 6.54, 12.23, 22.87, 42.78, 80.0)   # np.geomspace(1, 80, 8), rounded to 0.01
BAND_SNR_DB = 10
BAND_REALIZATIONS = 2


def band_edges(fc: float, fs: float = FS) -> tuple[float, float]:
    return fc / np.sqrt(2), min(fc * np.sqrt(2), 85.0, 0.49 * fs)


def band_seed(seg_id: str, fc: float, s: int) -> int:
    h = hashlib.sha256(f"{seg_id}|band{fc:.2f}".encode("utf-8")).digest()[:4]
    return int.from_bytes(h, "little") + int(s)


def band_noise_shape(size: int, fc: float, seed: int, fs: float = FS) -> np.ndarray:
    sos = butter(4, band_edges(fc, fs), btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.random.default_rng(seed).standard_normal(size))


def band_subdir(fc: float, s: int, snr_db: int = BAND_SNR_DB) -> str:
    """'band{fc:.2f}_snr{db}_s{s}' (parse_subdir -> ('band{fc:.2f}', db, s))."""
    return f"band{fc:.2f}_snr{int(snr_db)}_s{int(s)}"


def band_perturbed(seg_id: str, x_raw: np.ndarray, fc: float, snr_db: float, s: int) -> np.ndarray:
    x = np.asarray(x_raw, np.float64)
    y = x + scale_to_snr(x, band_noise_shape(len(x), fc, band_seed(seg_id, fc, s)), snr_db)
    assert abs(measured_snr_db(x, y) - snr_db) <= SNR_TOL_DB, (seg_id, fc, snr_db, s)
    return y

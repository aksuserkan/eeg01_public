import numpy as np

from eeg02 import lp40
from eeg02.config import load_config
from eeg02.data import preprocess
from eeg02.train import _net_method, is_signal, load_inputs


def test_filter_only_difference_and_effect():
    cfg = load_config()
    c = lp40.lp40_cfg(cfg)
    assert cfg["preprocess"]["bandpass_hz"] == [0.5, 85.0] and c["preprocess"]["bandpass_hz"] == [0.5, 40.0]
    c["preprocess"]["bandpass_hz"] = cfg["preprocess"]["bandpass_hz"]
    assert c == cfg
    t = np.arange(4096) / 173.61
    x = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 65 * t)
    s = np.abs(np.fft.rfft(preprocess(x, lp40.lp40_cfg(cfg)) * np.hanning(4096)))
    f = np.fft.rfftfreq(4096, 1 / 173.61)
    assert s[np.abs(f - 65).argmin()] < 0.02 * s[np.abs(f - 10).argmin()]


def test_names_route_to_the_right_network_and_input():
    assert is_signal("lp40_resnet1d") and not is_signal("lp40_stft")
    assert _net_method("lp40_resnet1d") == "resnet1d" and _net_method("resnet1d_noiseaug") == "resnet1d"
    cfg = load_config()
    a, b = load_inputs(cfg, "lp40_resnet1d", ["Z001"]), load_inputs(cfg, "resnet1d", ["Z001"])
    assert a.shape == b.shape == (1, 1, 4096) and not np.allclose(a, b)

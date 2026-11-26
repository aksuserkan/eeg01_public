import numpy as np
import pandas as pd
import pytest

from eeg02.config import load_config
from eeg02.data import crop, list_segments, preprocess
from eeg02.splits import assert_no_leak, make_protocol_splits, protocol_frame

CFG = load_config()


def synth_meta():
    rows = []
    for s, c3, c2 in [("Z", 0, None), ("O", 0, None), ("N", 1, 0), ("F", 1, 0), ("S", 2, 1)]:
        for i in range(100):
            rows.append(dict(seg_id=f"{s}{i + 1:03d}", set=s, class3=c3, class2=c2))
    m = pd.DataFrame(rows)
    m["class2"] = m["class2"].astype("Int64")
    return m


def test_protocol_sizes():
    m = synth_meta()
    assert len(protocol_frame(m, "P3")[0]) == 500
    p2 = protocol_frame(m, "P2")[0]
    assert len(p2) == 300 and not p2["set"].isin(["Z", "O"]).any()


@pytest.mark.parametrize("protocol,n", [("P3", 500), ("P2", 300)])
@pytest.mark.parametrize("use_groups", [False, True])
def test_no_leak(protocol, n, use_groups):
    m = synth_meta()
    groups = {s: s for s in m.seg_id}
    if use_groups:  # birkaç duplikat grubu
        groups["S042"] = groups["S057"] = groups["S094"] = "gx"
        groups["F017"] = groups["F035"] = "gy"
    for rep in (0, 1, 2):
        sp = make_protocol_splits(m, protocol, rep, 5, 0.15, groups if use_groups else None)
        tests = []
        for s in sp:
            assert_no_leak(s, groups if use_groups else None)
            tests += s["test"]
            assert len(s["train"]) + len(s["val"]) + len(s["test"]) == n
        assert sorted(tests) == sorted(protocol_frame(m, protocol)[0]["seg_id"])  # her segment tam 1 kez test


def test_deterministic():
    m = synth_meta()
    a = make_protocol_splits(m, "P3", 1, 5, 0.15)
    b = make_protocol_splits(m, "P3", 1, 5, 0.15)
    assert a == b
    assert a != make_protocol_splits(m, "P3", 2, 5, 0.15)


def test_val_fraction_and_stratified():
    m = synth_meta()
    s = make_protocol_splits(m, "P3", 0, 5, 0.15)[0]
    lab = m.set_index("seg_id")["class3"]
    assert abs(len(s["val"]) / (len(s["train"]) + len(s["val"])) - 0.15) < 0.02
    assert set(lab[s["val"]]) == {0, 1, 2}


def test_leak_detected():
    with pytest.raises(AssertionError):
        assert_no_leak(dict(train=["a", "b"], val=["c"], test=["b"]))


def test_preprocess_bandpass():
    fs = CFG["data"]["fs"]
    t = np.arange(4096) / fs
    x = np.sin(2 * np.pi * 10 * t) + 5 + np.sin(2 * np.pi * 0.05 * t) + np.sin(2 * np.pi * 86 * t)
    y = preprocess(x, CFG)
    assert y.shape == x.shape and np.isfinite(y).all()
    F = np.abs(np.fft.rfft(y)); f = np.fft.rfftfreq(4096, 1 / fs)
    assert F[np.argmin(abs(f - 10))] > 100  # 10 Hz korunur
    assert abs(y.mean()) < 0.05  # DC gider


def test_crop():
    assert len(crop(np.zeros(4097), 4096)) == 4096
    with pytest.raises(ValueError):
        crop(np.zeros(100), 4096)


def test_real_data_if_present():
    try:
        segs = list_segments(CFG)
    except FileNotFoundError:
        pytest.skip("Bonn raw not downloaded")
    assert len(segs) == 500
    assert {s for _, s, _ in segs} == {"Z", "O", "N", "F", "S"}
    assert all(p.name[0].upper() == sid[0] for sid, _, p in segs)

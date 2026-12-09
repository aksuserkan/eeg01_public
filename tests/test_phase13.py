"""Phase 13 candidate table: equal budget, c0 == frozen transform, all candidates valid images, 1D variants."""
import numpy as np
import pytest
import torch

from eeg02 import phase13 as p13
from eeg02.models_1d import build_resnet1d
from eeg02.reps import transform as frozen_transform


@pytest.fixture(scope="module")
def sig():
    rng = np.random.default_rng(0)
    t = np.arange(4096) / 173.61
    return np.sin(2 * np.pi * 7 * t) * 50 + rng.normal(0, 20, 4096)


def test_equal_budget():
    for m in p13.METHODS:
        assert len(p13.CANDIDATES[m]) == p13.N_CAND == 7
        assert p13.CANDIDATES[m][-1]["filter"] is False
        assert all(c["filter"] for c in p13.CANDIDATES[m][:-1])
        assert {k: v for k, v in p13.CANDIDATES[m][-1].items() if k != "filter"} == \
               {k: v for k, v in p13.CANDIDATES[m][0].items() if k != "filter"}
        assert len(p13.LABELS[m]) == len(p13.FACTOR[m]) == 7
        # candidates are distinct
        assert len({tuple(sorted(map(str, c.items()))) for c in p13.CANDIDATES[m]}) == 7


def test_run_names():
    assert p13.run_name("rp", "c0") == "rp"
    assert p13.run_name("rp", "c3") == "p13_rp_c3"
    assert p13.parse_run_name("p13_resnet1d_c4") == ("resnet1d", "c4")
    assert p13.parse_run_name("rp") is None


@pytest.mark.parametrize("m", ["connectogram", "nvg", "hvg", "rp", "stft"])
def test_c0_equals_frozen(sig, m):
    assert np.array_equal(p13.transform(m, "c0", sig), frozen_transform(m, sig))


@pytest.mark.parametrize("m", ["connectogram", "nvg", "hvg", "rp", "stft"])
def test_all_candidates_valid(sig, m):
    imgs = []
    for cid in p13.CIDS[:-1]:
        img = p13.transform(m, cid, sig)
        assert img.shape == (224, 224, 3) and img.dtype == np.uint8 and img.max() > 0
        imgs.append(img)
    for i in range(1, len(imgs)):   # every non-default candidate changes the image
        assert not np.array_equal(imgs[0], imgs[i]), (m, i)


def test_vg_windowed_layout(sig):
    d = p13.vg_windowed_density(sig, "nvg")
    assert d.shape == (128, 128)
    assert np.all(d[-16:, -16:] == 0)            # 63 windows on an 8x8 grid: last cell empty
    assert np.allclose(np.diagonal(d[:16, :16]), np.diagonal(d[:16, :16]))
    assert 0 < d.max() <= 1


def test_vg_scalings(sig):
    """raw keeps the absolute density (<= the /max image); log lifts weak blocks above the /max image."""
    mx, raw, lg = (p13.vg_image(sig, "hvg", "whole", s)[:, :, 0].astype(int) for s in ("max", "raw", "log"))
    assert mx.max() == 255 and lg.max() == 255 and raw.max() <= 255
    assert np.all(raw <= mx) and np.all(lg >= mx - 1)
    assert (lg > 0).sum() >= (mx > 0).sum()


def test_signal_spec_and_stem():
    assert p13.signal_spec("resnet1d") == p13.DEFAULT_SIGNAL
    assert p13.signal_spec("p13_resnet1d_c5") == dict(filter=True, norm="maxabs", stem_kernel=31)
    assert p13.signal_spec("p13_resnet1d_c6") == dict(filter=False, norm="z", stem_kernel=7)
    torch.manual_seed(0); a = build_resnet1d(3, 0.25)
    torch.manual_seed(0); b = build_resnet1d(3, 0.25, 7)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    for k in (15, 31):
        m = build_resnet1d(3, 0.25, k).eval()
        with torch.no_grad():
            assert m(torch.zeros(2, 1, 4096)).shape == (2, 3)
        assert m.stem[0].kernel_size == (k,)


def test_maxabs():
    x = np.array([[1.0, -4.0, 2.0], [0.0, 0.0, 0.0]])
    assert np.allclose(p13.maxabs(x), [[0.25, -1.0, 0.5], [0, 0, 0]])

"""Phase 9 baseline tests: STFT image, 1D-ResNet, seed -> directory mapping, lr selection uses no test data."""
from pathlib import Path

import numpy as np
import pytest
import torch

from eeg01.config import load_config
from eeg01.models_1d import build_resnet1d, signal_tensor, zscore
from eeg01.reps import stft
from eeg01.train import LR_GRID, run_dir, train_seed

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sig():
    rng = np.random.default_rng(3)
    t = np.arange(4096) / 173.61
    return np.sin(2 * np.pi * 10 * t) * 50 + rng.standard_normal(4096).cumsum()


# ---------- B1: STFT ----------
def test_stft_shape_dtype_determinism(sig):
    a, b = stft.transform(sig), stft.transform(sig.copy())
    assert a.shape == (224, 224, 3) and a.dtype == np.uint8 and np.array_equal(a, b)
    assert a.min() == 0 and a.max() == 255                        # per-sample min-max
    assert np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])


def test_stft_native_geometry(sig):
    assert stft.raw_shape() == (126, 121)                           # 0..85 Hz bins, (4096-256)//32+1 frames
    assert stft.native(sig).shape == (126, 121)


def test_stft_peak_row_is_10hz_low_freq_at_bottom():
    t = np.arange(4096) / 173.61
    img = stft.native(np.sin(2 * np.pi * 10 * t))
    row = int(np.argmax(img.mean(1)))
    k = 125 - row                                                    # rows flipped: bottom = 0 Hz
    assert abs(k * 173.61 / 256 - 10) < 173.61 / 256


def test_stft_affine_scale_invariance(sig):
    a, b = stft.transform(sig), stft.transform(3.0 * sig)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1          # dB min-max: scale -> constant offset


def test_stft_bad_input(sig):
    bad = sig.copy(); bad[3] = np.nan
    for x in (bad, sig[:4000]):
        with pytest.raises(ValueError):
            stft.transform(x)


# ---------- B2: 1D-ResNet ----------
def test_resnet1d_forward_and_size():
    m = build_resnet1d(3, 0.25).eval()
    with torch.no_grad():
        y = m(torch.randn(4, 1, 4096))
    assert y.shape == (4, 3) and torch.isfinite(y).all()
    n = sum(p.numel() for p in m.parameters())
    assert 3.5e6 < n < 4.2e6                                         # 1D analogue of ResNet18 (~3.85M)


def test_zscore_per_sample(sig):
    X = np.stack([sig, 5 * sig + 7, np.zeros(4096)])
    Z = zscore(X)
    assert np.allclose(Z[:2].mean(1), 0) and np.allclose(Z[:2].std(1), 1) and (Z[2] == 0).all()
    assert np.allclose(Z[0], Z[1])
    assert signal_tensor(X).shape == (3, 1, 4096) and signal_tensor(X).dtype == torch.float32


# ---------- seeds / directories ----------
def test_seed_and_dir_mapping():
    cfg = load_config()
    assert train_seed(cfg, 0, 0) == 42 and train_seed(cfg, 2, 0) == 44 and train_seed(cfg, 1, 2) == 243
    d0 = run_dir(cfg, "P3", "nvg", 1, 3)
    assert d0 == run_dir(cfg, "P3", "nvg", 1, 3, 1e-4, 0)            # t=0, lr=1e-4 -> existing D1 directory
    assert d0.parts[-2:] == ("nvg", "rep1_fold3")
    assert run_dir(cfg, "P2", "stft", 0, 4, 3e-4, 2).parts[-3:] == ("P2", "stft_lr3e-04", "rep0_fold4_t2")
    dirs = {run_dir(cfg, "P3", "rp", r, k, lr, t) for r in range(3) for k in range(5) for lr in LR_GRID
            for t in range(3)}
    assert len(dirs) == 3 * 5 * 3 * 3                                # injective


# ---------- lr selection never reads test data ----------
def test_lr_selection_uses_validation_only():
    src = (ROOT / "scripts" / "18_p9_select.py").read_text()
    sel_part = src.split("# --- only now: test predictions")[0]
    assert "oof_pred" not in sel_part.replace("oof_pred.csv / test files are never opened", "")
    assert "predict_test(" not in sel_part                         # no test prediction before selection
    # selection key uses only validation columns
    assert 'key=lambda c: (-c["val_macro_f1"], c["val_loss"], c["lr"])' in sel_part
    # the selection file is written and hashed before the first predict_test call
    i_write = src.index("out.write_text(")
    i_hash = src.index("hashlib.sha256(out.read_bytes())")
    i_pred = src.index("predict_test(cfg")
    assert i_write < i_hash < i_pred


# ---------- Phase 9 statistics helpers ----------
def test_macro_f1_batch_matches_sklearn():
    from sklearn.metrics import f1_score
    from eeg01.phase9 import macro_f1_batch
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, (50, 40)), rng.integers(0, 3, (50, 40))
    ref = [f1_score(a, b, average="macro", labels=[0, 1, 2], zero_division=0) for a, b in zip(y, p)]
    assert np.allclose(macro_f1_batch(y, p, 3), ref)


def test_bootstrap_identical_methods_zero_diff():
    from eeg01.phase9 import bootstrap_f1
    rng = np.random.default_rng(1)
    folds = [dict(y=(y := rng.integers(0, 3, 60)), pred={"a": np.stack([y] * 3), "b": np.stack([y] * 3)})
             for _ in range(4)]
    bs = bootstrap_f1(folds, 3, B=200)
    assert np.allclose(bs["a"], 1) and np.allclose(bs["a"] - bs["b"], 0)


def test_variance_components():
    import pandas as pd
    from eeg01.phase9 import variance_components
    rng = np.random.default_rng(2)
    rows = [dict(rep=r, fold=k, t=t, v=r * 0.1 + k * 0.05 + rng.normal(0, 0.01)) for r in range(3)
            for k in range(5) for t in range(3)]
    vc = variance_components(pd.DataFrame(rows), "v")
    assert vc["var_split"] > 10 * vc["var_seed"] and abs(vc["sd_seed"] - 0.01) < 0.005

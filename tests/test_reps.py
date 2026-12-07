"""Faz 2 birim testleri: şekil/dtype, determinizm, değişmezlikler, Connectogram referansları."""
import importlib.util
import itertools
from pathlib import Path

import cv2
import numpy as np
import pytest

from eeg02.reps import METHODS, connectogram as cg, rp
from eeg02.reps._visibility import adjacency
from eeg02.reps.common import area_matrix, area_resize

ORIGINAL = Path("/mnt/data/yedek/Dropbox_2025_10_08/Python/graph/graphGramSlice.py")


@pytest.fixture(scope="module")
def sig():
    rng = np.random.default_rng(1)
    return np.round(rng.standard_normal(4096).cumsum() * 20)      # Bonn gibi tamsayı değerli


# ---------- genel ----------
@pytest.mark.parametrize("m", list(METHODS))
def test_shape_dtype_determinism(m, sig):
    a, b = METHODS[m].transform(sig), METHODS[m].transform(sig.copy())
    assert a.shape == (224, 224, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert a.max() > 0                                              # görüntü boş değil


@pytest.mark.parametrize("m", list(METHODS))
def test_bad_input(m, sig):
    bad = sig.copy(); bad[5] = np.nan
    with pytest.raises(ValueError):
        METHODS[m].transform(bad)
    with pytest.raises(ValueError):
        METHODS[m].transform(sig[:4000])
    with pytest.raises(ValueError):
        METHODS[m].transform(np.stack([sig, sig]))


@pytest.mark.parametrize("m", list(METHODS))
@pytest.mark.parametrize("const", [0.0, 7.0, -3.0])
def test_constant_input_does_not_crash(m, const):
    img = METHODS[m].transform(np.full(4096, const))
    assert img.shape == (224, 224, 3) and img.dtype == np.uint8


def test_area_matrix_matches_cv2_inter_area():
    rng = np.random.default_rng(0)
    a = rng.random((512, 300)).astype(np.float32)
    ours = area_resize(a.astype(np.float64), 224)
    ref = cv2.resize(a, (224, 224), interpolation=cv2.INTER_AREA)
    assert np.allclose(ours, ref, atol=1e-5)
    assert np.allclose(area_matrix(4096, 224).sum(axis=1), 1.0)


# ---------- NVG / HVG ----------
def _ref_edges(x, kind):
    n, e = len(x), set()
    for i, j in itertools.combinations(range(n), 2):
        ks = range(i + 1, j)
        if kind == "nvg":
            ok = all((x[k] - x[i]) * (j - i) < (x[j] - x[i]) * (k - i) for k in ks)
        else:
            ok = all(x[k] < min(x[i], x[j]) for k in ks)
        if ok:
            e.add((i, j))
    return e


@pytest.mark.parametrize("kind", ["nvg", "hvg"])
def test_visibility_matches_definition(kind):
    x = np.random.default_rng(3).integers(-9, 9, 60).astype(float)
    a = adjacency(x, kind)
    got = {(i, j) for i, j in zip(*a.nonzero()) if i < j}
    assert got == _ref_edges(x, kind)
    assert (a != a.T).nnz == 0 and a.diagonal().sum() == 0


@pytest.mark.parametrize("kind", ["nvg", "hvg"])
def test_visibility_affine_invariance(kind, sig):
    a0 = adjacency(sig, kind)
    a1 = adjacency(3.0 * sig + 100.0, kind)
    assert (a0 != a1).nnz == 0
    assert np.array_equal(METHODS[kind].transform(sig), METHODS[kind].transform(3.0 * sig + 100.0))


# ---------- RP ----------
def test_rp_recurrence_rate_and_shape(sig):
    r = rp.recurrence(sig)
    n = r.shape[0]
    assert r.shape == (4094, 4094) and r.diagonal().all()
    rr = (r.sum() - n) / (n * (n - 1))                              # off-diagonal
    assert 0.0995 <= rr <= 0.1100                                   # tam %10; bağlar hafifçe üste taşır


def test_rp_scale_offset_invariance(sig):
    assert np.array_equal(rp.transform(sig), rp.transform(2.5 * sig - 40.0))


# ---------- Connectogram ----------
def test_connectogram_native_size(sig):
    n = cg.native(sig)
    assert n.shape == (256, 63, 3) == cg.raw_shape()


def test_quantize_cases():
    q = cg.quantize
    assert q(np.array([-2., -1, 0, 1, 2]), 4).tolist() == [0, 1, 2, 3, 3]
    assert q(np.array([-4., 1, 2]), 4).tolist() == [0, 2, 3]
    assert q(np.zeros(3), 4).tolist() == [2, 2, 2]
    assert q(np.full(3, 7.0), 4).tolist() == [3, 3, 3]
    assert q(np.full(3, -7.0), 4).tolist() == [0, 0, 0]


def _col(levels, scale, jump, ws=2, thr=-1):
    c = cg.layer_columns(np.array([levels]), jump, scale, ws, thr)[0]
    return {int(i): int(c[i]) for i in np.nonzero(c)[0]}


def test_hand_derived_columns():
    # elle çıkarılmış: kuyruk ilk iki ham örnekle (y0,y1) başlar
    assert _col([0, 1, 2, 1], 4, 1) == {0: 127, 1: 127, 2: 127, 4: 127, 5: 255, 6: 127, 9: 127}
    assert _col([0, 1, 2, 1], 4, 2) == {0: 255, 2: 255, 4: 255, 6: 255}
    assert _col([0, 1, 1, 1], 4, 1, thr=0) == {1: 255, 4: 127}


def _literal_port(y, jump, scale, ws, thr):
    """gGram iç döngüsünün birebir portu; prev KOPYA (tek bilinçli sapma)."""
    m = np.zeros((scale, scale))
    prev = y[:ws].copy()
    for just in y[::jump]:
        for j in range(ws):
            if abs(prev[j] - just) > thr:
                m[prev[j]][just] += 1
                if j != 0:
                    prev[j - 1] = prev[j]
        prev[ws - 1] = just
    return (m / m.max() * 255).astype(int).flatten().astype(np.uint8)


def test_vectorized_equals_literal_port(sig):
    n = cg.native(sig, {"gGram_compat": False})                      # v1
    y = cg.quantize(sig, 16)
    for t in (0, 17, 62):
        w = y[t * 64:t * 64 + 128]
        for L, j in enumerate((1, 3, 5)):
            assert np.array_equal(n[:, t, L], _literal_port(w, j, 16, 2, -1))


def test_connectogram_column_min_is_zero(sig):
    assert (cg.native(sig).min(axis=0) == 0).all()                  # min-max == m/max


def _literal_gGram(y_all, jumps=(1, 3, 5), scale=16, ws=2, thr=-1, wl=128, hop=64):
    """Yazarların gGram iç döngüsünün birebir kopyası (prev = y[:ws] GÖRÜNÜM; katmanlar aynı y'yi paylaşır)."""
    n_t = (len(y_all) - wl) // hop + 1
    out = np.zeros((scale * scale, n_t, len(jumps)), np.uint8)
    for t in range(n_t):
        y = y_all[t * hop:t * hop + wl].copy()
        for L, jump in enumerate(jumps):
            m = np.zeros((scale, scale))
            prev = y[:ws]
            for just in y[::jump]:
                for j in range(ws):
                    if abs(prev[j] - just) > thr:
                        m[prev[j]][just] += 1
                        if j != 0:
                            prev[j - 1] = prev[j]
                prev[ws - 1] = just
            if m.max() > 0:
                m = m / m.max()
            out[:, t, L] = (m * 255).astype(int).flatten().astype(np.uint8)
    return out


def test_v2_equals_literal_gGram_alias(sig):
    y = cg.quantize(sig, 16)
    assert np.array_equal(cg.native(sig), _literal_gGram(y))
    # pencere uzunluğu / ws farklı olunca da (genel türetim)
    p = dict(window_size=3, jump=(1, 2, 4), win_length=64, hop_length=32)
    assert np.array_equal(cg.native(sig, p), _literal_gGram(y, (1, 2, 4), ws=3, wl=64, hop=32))


def test_v1_v2_differ_only_slightly(sig):
    a, b = cg.native(sig).astype(int), cg.native(sig, {"gGram_compat": False}).astype(int)
    assert not np.array_equal(a, b) and np.abs(a - b).mean() / 255 < 0.02


@pytest.mark.skipif(not ORIGINAL.exists(), reason="authors' gGram file not available")
def test_v2_equals_authors_gGram(sig):
    spec = importlib.util.spec_from_file_location("gGramSlice", ORIGINAL)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ref = mod.gGram(sig.copy(), jump=[1, 3, 5], n_time=0, scale=16, windowSize=2,
                    neighDiffThreshold=-1, win_length=128, hop_length=64)
    assert np.array_equal(ref, cg.native(sig))


@pytest.mark.skipif(not ORIGINAL.exists(), reason="authors' gGram file not available")
def test_against_authors_gGram_first_layer_first_columns(sig):
    spec = importlib.util.spec_from_file_location("gGramSlice", ORIGINAL)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ref = mod.gGram(sig.copy(), jump=[1, 3, 5], n_time=0, scale=16, windowSize=2,
                    neighDiffThreshold=-1, win_length=128, hop_length=64)
    ours = cg.native(sig, {"gGram_compat": False})                  # v1
    assert ref.shape == ours.shape
    # v1: yazarların kodu `prev`'i y'nin görünümü olarak yerinde bozar (bilinçli sapma): tam eşitlik beklenmez,
    # ama sapma küçük olmalı ([redacted: internal project] ölçümü: ortalama |fark| ~ %0.5 tam ölçek).
    assert np.abs(ref.astype(int) - ours.astype(int)).mean() / 255 < 0.02

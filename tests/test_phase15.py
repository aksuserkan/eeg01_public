"""Phase 15 (CHB-MIT) unit tests: labels, folds, sampling, leakage assert, events, EDF/WFDB parsing (synthetic)."""
import numpy as np
import pandas as pd
import pytest

from eeg02 import chb
from eeg02.config import load_config

cfg = load_config()


def test_fs_and_resample_length():
    assert chb.fs_out(cfg) == pytest.approx(173.6)
    x = np.random.default_rng(0).standard_normal(256 * 60)
    assert len(chb.resample(x, cfg)) == chb.n_resampled(len(x), cfg)


def test_window_grid():
    st = chb.window_starts(4096 + 2048 * 3 + 10, 4096, 2048)
    assert st.tolist() == [0, 2048, 4096, 6144]
    assert chb.window_starts(4000, 4096, 2048).size == 0


def test_labels():
    st = np.arange(0, 2000, 10.0)
    lab, idx = chb.label_windows(st, 20.0, [(1000, 1100)], [(1000, 1100)], [], 300)
    d = dict(zip(st, lab))
    assert d[1000.0] == chb.ICTAL and d[1080.0] == chb.ICTAL and d[1090.0] == chb.BOUNDARY
    assert d[990.0] == chb.BOUNDARY and d[700.0] == chb.PERI and d[1390.0] == chb.PERI and d[1400.0] == chb.NONICTAL
    assert d[600.0] == chb.NONICTAL and d[1500.0] == chb.NONICTAL
    assert (idx[lab == chb.ICTAL] == 0).all()


def test_labels_neighbour_file_buffer_and_conflict():
    st = np.arange(0, 1000, 10.0)
    lab, _ = chb.label_windows(st, 20.0, [], [(-100, -50)], [], 300)       # seizure in previous file
    assert lab[st < 250].tolist() == [chb.PERI] * int((st < 250).sum()) and lab[st >= 250][0] == chb.NONICTAL
    lab, _ = chb.label_windows(st, 20.0, [(500, 600)], [(500, 600), (480, 500)], [(480, 500)], 300)
    assert lab[st == 470][0] == chb.CONFLICT


def test_reconcile():
    sz, cf = chb.reconcile([(10, 50)], [(20, 60)])
    assert sz == [(20, 50)] and cf == [(10, 20), (50, 60)]
    assert chb.reconcile([(10, 50)], None) == ([(10, 50)], [])


def test_n_ictal_windows_matches_labels():
    n_in, sz = 256 * 600, [(100.0, 180.0)]
    st = chb.window_starts(chb.n_resampled(n_in, cfg), 4096, 2048) / chb.fs_out(cfg)
    lab, _ = chb.label_windows(st, 4096 / chb.fs_out(cfg), sz, sz, [], 300)
    assert chb.n_ictal_windows(n_in, sz, cfg) == int((lab == chb.ICTAL).sum()) > 0


def _stats(n=23):
    rng = np.random.default_rng(1)
    return pd.DataFrame(dict(patient_group_id=[f"P{i:02d}" for i in range(n)], ictal_s=rng.integers(0, 900, n),
                             hours=rng.uniform(10, 80, n), n_ictal_windows=rng.integers(0, 40, n)))


def test_folds_each_group_tested_once_and_val_has_ictal():
    st = _stats()
    outer = chb.assign_group_folds(st, 5, 42)
    ft = chb.fold_table(st, outer, 0.15, 42)
    chb.check_group_folds(ft)
    elig = set(st.patient_group_id[st.n_ictal_windows > 0])
    assert set(ft[ft.role == "val"].patient_group_id) <= elig
    assert ft.equals(chb.fold_table(st, chb.assign_group_folds(st, 5, 42), 0.15, 42))   # deterministic


def _windows():
    rows = []
    for g, n_i, n_n in [("A", 10, 200), ("B", 0, 30), ("C", 5, 3)]:
        rows += [dict(patient_group_id=g, task_label=1)] * n_i + [dict(patient_group_id=g, task_label=0)] * n_n
    return pd.DataFrame(rows)


def test_sample_role_budget_and_spread():
    w = _windows()
    ix = chb.sample_role(w, 5, 0)
    s = w.loc[ix]
    assert (s.task_label == 1).sum() == 15 and (s.task_label == 0).sum() == 75
    per = s[s.task_label == 0].patient_group_id.value_counts()
    assert per["C"] == 3 and per["B"] == 30 and per["A"] == 42          # capped groups, remainder redistributed
    assert np.array_equal(ix, chb.sample_role(w, 5, 0))


def test_balanced_test():
    w = _windows()
    s = w.loc[chb.balanced_test(w, 42)]
    assert (s.groupby("patient_group_id").task_label.agg(lambda v: (v == 1).sum() == (v == 0).sum())).loc[["A"]].all()
    assert (s.task_label == 1).sum() == 15


def test_group_leak_assert():
    win = pd.DataFrame(dict(patient_group_id=["A", "A", "B", "C"], record=["a1", "a2", "b1", "c1"],
                            seizure_uid=["", "", "", ""], sha256=["h1", "h2", "h3", "h4"]))
    ft = pd.DataFrame(dict(fold=0, patient_group_id=["A", "B", "C"], role=["train", "val", "test"]))
    chb.assert_no_group_leak(win, ft, 0, dict(train=np.array([0, 1]), val=np.array([2]), test=np.array([3])))
    with pytest.raises(AssertionError):
        chb.assert_no_group_leak(win, ft, 0, dict(train=np.array([0, 3]), val=np.array([2]), test=np.array([3])))
    win.loc[3, "sha256"] = "h1"
    with pytest.raises(AssertionError):
        chb.assert_no_group_leak(win, ft, 0, dict(train=np.array([0, 1]), val=np.array([2]), test=np.array([3])))


def test_events():
    det = chb.merge_detections(np.array([0, 10, 200]), np.array([20, 30, 220]), 60)
    assert det == [(0, 30), (200, 220)]
    pred = pd.DataFrame(dict(record="r", start_s=[0, 10, 100, 200, 300], end_s=[20, 30, 120, 220, 320],
                             y_pred=[0, 0, 1, 0, 1]))
    sz = pd.DataFrame(dict(record=["r"], seizure_uid=["r#0"], onset_s=[110.0], offset_s=[150.0]))
    rec = pd.DataFrame(dict(patient_group_id=["A"], duration_s=[3600.0 + 40]), index=["r"])
    s, r = chb.score_events(pred, sz, rec, 60)
    assert s.detected.tolist() == [True] and r.false_alarms.tolist() == [1] and r.hours.iloc[0] == pytest.approx(1.0)


def test_wfdb_and_summary(tmp_path):
    words = [(32 << 10) | 512, (33 << 10) | 256, 0]                       # onset at 512, offset at 768 samples
    (tmp_path / "x.seizures").write_bytes(b"".join(w.to_bytes(2, "little") for w in words))
    assert chb.read_wfdb_seizures(tmp_path / "x.seizures", 256) == [(2.0, 3.0)]
    text = ("Data Sampling Rate: 256 Hz\nFile Name: chb01_01.edf\nFile Start Time: 23:00:00\nFile End Time: 24:00:00\n"
            "Number of Seizures in File: 0\nFile Name: chb01_02.edf\nFile Start Time: 00:00:05\n"
            "File End Time: 1:00:05\nNumber of Seizures in File: 1\nSeizure Start Time: 10 seconds\n"
            "Seizure End Time: 40 seconds\n")
    fs, recs = chb.parse_summary(text)
    assert fs == 256 and recs[1].start_clock_s == 86405 and recs[1].seizures == [(10.0, 40.0)]
    ctx = chb.case_context(recs, {r.record: r.seizures for r in recs}, {})
    assert ctx["chb01_01"] == [(3615.0, 3645.0)]


@pytest.mark.skipif(not (chb.chb_root(cfg) / "windows.csv.gz").exists(), reason="CHB-MIT windows not prepared")
def test_real_folds_frozen_and_leak_free():
    from eeg02 import chb_train as ct
    win = ct.windows(cfg)
    seen = []
    for k in range(cfg["chbmit"]["n_folds"]):
        ix = ct.fold_indices(cfg, k)                       # re-checks the frozen index file + leakage assert
        y = win.loc[ix["train"], "task_label"]
        assert (y >= 0).all() and (y == 0).sum() == 5 * (y == 1).sum()
        assert (win.loc[ix["test"], "label"] != chb.FLAT).all()
        seen.append(ix["test"])
    allt = np.concatenate(seen)
    assert len(allt) == len(np.unique(allt)) == int((win.label != chb.FLAT).sum())   # every window tested once

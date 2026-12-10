"""Phase 15: CHB-MIT Scalp EEG (PhysioNet chbmit 1.0.0) — EDF reading, annotations, windows, patient-group splits,
train/val sampling and event scoring. Rules: docs/reports/preregistration_phase15.md (frozen before any signal).

Everything here is a deterministic function of one record (resampling, per-window preprocessing) or of annotation
metadata (labels, folds); nothing is fitted on any patient. EDF / summary / WFDB parsing follows the PhysioNet file
formats (reader re-used from the internal [redacted: internal project] code base).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .config import data_root

ICTAL, NONICTAL, BOUNDARY, PERI, CONFLICT, FLAT = "ictal", "nonictal", "boundary", "peri_ictal", "conflict", "flat"
TASK_LABEL = {NONICTAL: 0, ICTAL: 1}
METHODS = ["connectogram", "nvg", "hvg", "rp", "stft", "resnet1d"]
ARMS = ["bonn_frozen", "chb_tuned"]


def chb_root(cfg: dict) -> Path:
    return data_root(cfg) / "chbmit"


def fs_out(cfg: dict) -> float:
    c = cfg["chbmit"]
    return c["fs_in"] * c["resample_up"] / c["resample_down"]


# ------------------------------------------------------------------------------------------------------- EDF
@dataclass(frozen=True)
class EdfHeader:
    labels: tuple[str, ...]
    n_records: int
    record_s: float
    samples_per_record: tuple[int, ...]
    phys_min: np.ndarray
    phys_max: np.ndarray
    dig_min: np.ndarray
    dig_max: np.ndarray
    header_bytes: int

    @property
    def fs(self) -> tuple[float, ...]:
        return tuple(n / self.record_s for n in self.samples_per_record)

    @property
    def duration_s(self) -> float:
        return self.n_records * self.record_s


def read_edf_header(path: str | Path) -> EdfHeader:
    with open(path, "rb") as f:
        h = f.read(256)
        if h[:8].strip() != b"0":
            raise ValueError(f"{path}: not an EDF file")
        ns = int(h[252:256])
        sh = f.read(256 * ns)
    header_bytes, record_s, off = int(h[184:192]), float(h[244:252]), 0

    def field_(width: int) -> list[str]:
        nonlocal off
        vals = [sh[off + i * width: off + (i + 1) * width].decode("ascii").strip() for i in range(ns)]
        off += width * ns
        return vals

    labels = field_(16)
    field_(80), field_(8)
    pmin, pmax, dmin, dmax = (np.array(field_(8), dtype=float) for _ in range(4))
    field_(80)
    spr = tuple(int(v) for v in field_(8))
    n_records = int(h[236:244])
    if n_records < 0:
        n_records = (Path(path).stat().st_size - header_bytes) // (2 * sum(spr))
    return EdfHeader(tuple(labels), n_records, record_s, spr, pmin, pmax, dmin, dmax, header_bytes)


def read_edf_channel(path: str | Path, index: int, header: EdfHeader | None = None) -> np.ndarray:
    """One signal in physical units (float64) over all data records (equal rates required)."""
    hd = header or read_edf_header(path)
    if len(set(hd.samples_per_record)) != 1:
        raise ValueError(f"{path}: mixed sampling rates")
    spr, ns = hd.samples_per_record[0], len(hd.labels)
    mm = np.memmap(path, dtype="<i2", mode="r", offset=hd.header_bytes, shape=(hd.n_records, ns, spr))
    d = np.asarray(mm[:, index, :]).reshape(-1).astype(np.float64)
    gain = (hd.phys_max[index] - hd.phys_min[index]) / (hd.dig_max[index] - hd.dig_min[index])
    return (d - hd.dig_min[index]) * gain + hd.phys_min[index]


def normalise_label(label: str) -> str:
    return re.sub(r"-\d$", "", label.strip().upper())


def find_channel(labels, name: str) -> int | None:
    target = normalise_label(name)
    for i, lab in enumerate(labels):
        if normalise_label(lab) == target:
            return i
    return None


# ----------------------------------------------------------------------------------------------- annotations
@dataclass
class RecordInfo:
    record: str
    file: str
    start_clock_s: float | None
    end_clock_s: float | None
    seizures: list[tuple[float, float]] = field(default_factory=list)


def _clock(text: str) -> float:
    hh, mm, ss = (int(v) for v in text.strip().split(":"))
    return hh * 3600 + mm * 60 + ss


def parse_summary(text: str) -> tuple[float | None, list[RecordInfo]]:
    """`chbNN-summary.txt` -> (fs, records). Clock times are made monotonic over midnight roll-overs."""
    m = re.search(r"Data Sampling Rate:\s*([\d.]+)", text)
    fs = float(m.group(1)) if m else None
    records: list[RecordInfo] = []
    cur, pending, day, last = None, None, 0.0, None
    for raw in text.splitlines():
        line = raw.strip()
        mf = re.match(r"File Name:\s*(\S+)", line)
        if mf:
            cur = RecordInfo(Path(mf.group(1)).stem, mf.group(1), None, None)
            records.append(cur)
            continue
        if cur is None:
            continue
        ms = re.match(r"File Start Time:\s*([\d:]+)", line)
        if ms:
            t = _clock(ms.group(1))
            if last is not None and t + day < last:
                day += 86400
            cur.start_clock_s = t + day
            last = cur.start_clock_s
            continue
        me = re.match(r"File End Time:\s*([\d:]+)", line)
        if me:
            t = _clock(me.group(1)) + day
            if cur.start_clock_s is not None and t < cur.start_clock_s:
                t += 86400
            cur.end_clock_s = t
            continue
        mo = re.match(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", line)
        if mo:
            pending = float(mo.group(1))
            continue
        mx = re.match(r"Seizure\s*\d*\s*End Time:\s*(\d+)", line)
        if mx:
            if pending is None:
                raise ValueError(f"{cur.file}: seizure end without start")
            cur.seizures.append((pending, float(mx.group(1))))
            pending = None
    return fs, records


def read_wfdb_seizures(path: str | Path, fs: float) -> list[tuple[float, float]]:
    """Seizure intervals (s) from a `.edf.seizures` WFDB annotation file (onset type 32, offset type 33)."""
    b = Path(path).read_bytes()
    t, i, marks = 0, 0, []
    while i + 1 < len(b):
        w = b[i] | (b[i + 1] << 8)
        i += 2
        a, inc = w >> 10, w & 0x3FF
        if a == 0 and inc == 0:
            break
        if a == 59:
            hi, lo = b[i] | (b[i + 1] << 8), b[i + 2] | (b[i + 3] << 8)
            skip = (hi << 16) | lo
            t += skip - (1 << 32) if skip & 0x80000000 else skip
            i += 4
        elif a == 63:
            i += inc + (inc & 1)
        elif a in (60, 61, 62):
            pass
        else:
            t += inc
            if a in (32, 33):
                marks.append((a, t))
    out, onset = [], None
    for a, s in marks:
        if a == 32:
            onset = s
        elif onset is not None:
            out.append((onset / fs, s / fs))
            onset = None
    return out


def reconcile(summary, wfdb):
    """(seizures, conflicts): intersection of summary and WFDB intervals is the seizure, the rest a conflict."""
    if not wfdb or len(wfdb) != len(summary):
        return list(summary), []
    seizures, conflicts = [], []
    for (a, b), (c, d) in zip(summary, wfdb):
        on, off = max(a, c), min(b, d)
        if off <= on:
            raise ValueError(f"annotations {a, b} and {c, d} do not overlap")
        seizures.append((on, off))
        conflicts += [iv for iv in ((min(a, c), on), (off, max(b, d))) if iv[1] > iv[0]]
    return seizures, conflicts


def case_context(records: list[RecordInfo], seizures: dict[str, list], conflicts: dict[str, list]) -> dict:
    """record -> all seizure and conflict intervals of the case on that record's time axis (own only if no clock)."""
    absolute = [(r.start_clock_s + on, r.start_clock_s + off) for r in records if r.start_clock_s is not None
                for on, off in seizures.get(r.record, []) + conflicts.get(r.record, [])]
    out = {}
    for r in records:
        own = seizures.get(r.record, []) + conflicts.get(r.record, [])
        out[r.record] = own if r.start_clock_s is None else \
            [(on - r.start_clock_s, off - r.start_clock_s) for on, off in absolute]
    return out


# ------------------------------------------------------------------------------------------- signal / windows
def resample(x: np.ndarray, cfg: dict) -> np.ndarray:
    c = cfg["chbmit"]
    return resample_poly(x, c["resample_up"], c["resample_down"])


def n_resampled(n_in: int, cfg: dict) -> int:
    c = cfg["chbmit"]
    return int(np.ceil(n_in * c["resample_up"] / c["resample_down"]))


def window_starts(n_samples: int, win: int, hop: int) -> np.ndarray:
    if n_samples < win:
        return np.zeros(0, dtype=np.int64)
    return np.arange((n_samples - win) // hop + 1, dtype=np.int64) * hop


def label_windows(starts_s: np.ndarray, win_s: float, seizures, context, conflicts, buffer_s: float):
    """Labels of windows [s, s + win_s): ictal (inside one seizure of the record), boundary (partial overlap),
    conflict (overlaps an annotation conflict, non-ictal), peri_ictal (within buffer of any case seizure/conflict),
    nonictal otherwise. Returns (labels, seizure index or -1)."""
    ends = starts_s + win_s
    lab = np.full(starts_s.size, NONICTAL, dtype=object)
    idx = np.full(starts_s.size, -1, dtype=int)
    for on, off in context:
        lab[(ends > on - buffer_s) & (starts_s < off + buffer_s)] = PERI
    for k, (on, off) in enumerate(seizures):
        overlap = (ends > on) & (starts_s < off)
        inside = (starts_s >= on) & (ends <= off)
        lab[overlap & ~inside] = BOUNDARY
        lab[inside] = ICTAL
        idx[overlap] = k
    for on, off in conflicts:
        lab[(ends > on) & (starts_s < off) & (lab != ICTAL)] = CONFLICT
    return lab, idx


def flat_fraction(x: np.ndarray) -> float:
    return float(np.mean(np.diff(x) == 0)) if x.size > 1 else 1.0


def window_sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


def n_ictal_windows(n_in: int, seizures, cfg: dict) -> int:
    """Number of fully-ictal grid windows of a record, from metadata only (used before windowing)."""
    c = cfg["chbmit"]
    st = window_starts(n_resampled(n_in, cfg), c["window"], c["hop"]) / fs_out(cfg)
    w = c["window"] / fs_out(cfg)
    return int(sum(((st >= on) & (st + w <= off)).sum() for on, off in seizures))


# ------------------------------------------------------------------------------------------- groups / folds
def patient_groups(cases, same_subject: dict[str, str]) -> dict[str, str]:
    return {c: "P" + same_subject.get(c, c).removeprefix("chb") for c in sorted(cases)}


def assign_group_folds(stats: pd.DataFrame, n_folds: int, seed: int) -> dict[str, int]:
    """Greedy balance: groups by descending ictal seconds (seeded tie break) to the fold with the fewest ictal
    seconds, then fewest groups, then fewest hours."""
    rng = np.random.default_rng(seed)
    order = stats.assign(_tie=rng.permutation(len(stats))).sort_values(["ictal_s", "_tie"], ascending=[False, True])
    load = [[0.0, 0, 0.0] for _ in range(n_folds)]
    out = {}
    for _, row in order.iterrows():
        k = min(range(n_folds), key=lambda f: (load[f][0], load[f][1], load[f][2], f))
        out[row.patient_group_id] = k
        load[k][0] += row.ictal_s
        load[k][1] += 1
        load[k][2] += row.hours
    return out


def inner_validation(train_groups, eligible: set, frac: float, seed: int) -> list[str]:
    """round(frac * n) groups (>= 1) with >= 1 ictal window, in a seeded permutation order."""
    groups = sorted(train_groups)
    n_val = max(1, int(round(frac * len(groups))))
    perm = np.random.default_rng(seed).permutation(len(groups))
    val = [groups[i] for i in perm if groups[i] in eligible][:n_val]
    if len(val) < n_val:
        raise ValueError("not enough groups with ictal windows for inner validation")
    return sorted(val)


def fold_table(stats: pd.DataFrame, outer: dict[str, int], frac: float, seed: int) -> pd.DataFrame:
    eligible = set(stats.loc[stats.n_ictal_windows > 0, "patient_group_id"])
    rows = []
    for k in sorted(set(outer.values())):
        rest = sorted(g for g, f in outer.items() if f != k)
        val = inner_validation(rest, eligible, frac, seed + 1000 + k)
        rows += [(k, g, "val" if g in val else "train") for g in rest]
        rows += [(k, g, "test") for g in sorted(g for g, f in outer.items() if f == k)]
    return pd.DataFrame(rows, columns=["fold", "patient_group_id", "role"])


def check_group_folds(folds: pd.DataFrame) -> None:
    for k, d in folds.groupby("fold"):
        assert not d.patient_group_id.duplicated().any(), f"fold {k}: group in two roles"
        assert set(d.role) == {"train", "val", "test"}, f"fold {k}: empty role"
    tested = folds[folds.role == "test"].patient_group_id.value_counts()
    assert set(tested.index) == set(folds.patient_group_id) and (tested == 1).all(), "every group tested once"


def roles(folds: pd.DataFrame, fold: int) -> dict[str, str]:
    d = folds[folds.fold == fold]
    return dict(zip(d.patient_group_id, d.role))


def assert_no_group_leak(win: pd.DataFrame, folds: pd.DataFrame, fold: int, ids: dict[str, np.ndarray]) -> None:
    """ids: role -> window indices used in that role. Groups, records, seizures and hashes pairwise disjoint and
    every window's group has exactly that role in the fold."""
    rmap = roles(folds, fold)
    sets = {}
    for r, ix in ids.items():
        w = win.loc[ix]
        assert (w.patient_group_id.map(rmap) == r).all(), f"fold {fold}: {r} windows from groups of another role"
        sets[r] = dict(g=set(w.patient_group_id), rec=set(w.record), sz=set(w.seizure_uid[w.seizure_uid != ""]),
                       h=set(w.sha256))
    rs = list(sets)
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            for key in ("g", "rec", "sz", "h"):
                inter = sets[rs[i]][key] & sets[rs[j]][key]
                assert not inter, f"fold {fold}: {rs[i]}/{rs[j]} share {key}: {sorted(inter)[:3]}"


# ------------------------------------------------------------------------------------------- sampling
def sample_role(w: pd.DataFrame, ratio: int, seed: int) -> np.ndarray:
    """All ictal windows + a seeded non-ictal sample of size ratio * n_ictal spread equally over the groups (capped
    by availability, remainder redistributed). `w` = task windows (task_label 0/1) of one role. Returns sorted index."""
    rng = np.random.default_rng(seed)
    ict = w.index[w.task_label == 1].to_numpy()
    non = w[w.task_label == 0]
    budget = ratio * len(ict)
    avail = {g: d.index.to_numpy() for g, d in non.groupby("patient_group_id")}
    take = {g: 0 for g in avail}
    left = min(budget, sum(len(v) for v in avail.values()))
    open_ = sorted(avail)
    while left > 0 and open_:
        share = max(1, left // len(open_))
        for g in list(open_):
            add = min(share, len(avail[g]) - take[g], left)
            take[g] += add
            left -= add
            if take[g] == len(avail[g]):
                open_.remove(g)
            if left == 0:
                break
    chosen = [np.sort(rng.permutation(avail[g])[:take[g]]) for g in sorted(avail)]
    return np.sort(np.concatenate([ict, *chosen]).astype(np.int64))


def balanced_test(w: pd.DataFrame, seed: int) -> np.ndarray:
    """All ictal + an equal seeded non-ictal sample per test group (separately reported scenario)."""
    rng = np.random.default_rng(seed)
    out = []
    for g, d in w.groupby("patient_group_id", sort=True):
        ict = d.index[d.task_label == 1].to_numpy()
        non = d.index[d.task_label == 0].to_numpy()
        out += [ict, np.sort(rng.permutation(non)[:len(ict)])]
    return np.sort(np.concatenate(out).astype(np.int64))


# ------------------------------------------------------------------------------------------- events
def merge_detections(starts, ends, cooldown_s: float) -> list[tuple[float, float]]:
    order = np.argsort(starts, kind="mergesort")
    out: list[list[float]] = []
    for s, e in zip(np.asarray(starts, float)[order], np.asarray(ends, float)[order]):
        if out and s - out[-1][1] <= cooldown_s:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def _overlaps(a0, a1, b0, b1) -> bool:
    return a0 < b1 and b0 < a1


def score_record(det, seizures) -> tuple[list[bool], int]:
    hit = [any(_overlaps(d0, d1, s0, s1) for d0, d1 in det) for s0, s1 in seizures]
    fa = sum(not any(_overlaps(d0, d1, s0, s1) for s0, s1 in seizures) for d0, d1 in det)
    return hit, fa


def score_events(pred: pd.DataFrame, seizures: pd.DataFrame, records: pd.DataFrame, cooldown_s: float):
    """pred: record, start_s, end_s, y_pred for every predicted (non-flat) test window. seizures: record,
    seizure_uid, onset_s, offset_s. records: record, patient_group_id, duration_s. Hours outside seizures use the
    full record duration. Returns (per-seizure, per-record) tables."""
    sz_by = {r: g for r, g in seizures.groupby("record")}
    rows_sz, rows_rec = [], []
    for rec, g in pred.groupby("record", sort=True):
        pos = g[g.y_pred == 1]
        det = merge_detections(pos.start_s.to_numpy(), pos.end_s.to_numpy(), cooldown_s)
        s = sz_by.get(rec, seizures.iloc[:0])
        hit, fa = score_record(det, list(zip(s.onset_s, s.offset_s)))
        for (_, row), h in zip(s.iterrows(), hit):
            rows_sz.append(dict(record=rec, seizure_uid=row.seizure_uid, duration_s=row.offset_s - row.onset_s,
                                detected=bool(h)))
        dur = float(records.loc[rec, "duration_s"])
        rows_rec.append(dict(record=rec, patient_group_id=records.loc[rec, "patient_group_id"],
                             n_detections=len(det), false_alarms=fa,
                             hours=(dur - float((s.offset_s - s.onset_s).sum())) / 3600.0))
    return pd.DataFrame(rows_sz), pd.DataFrame(rows_rec)

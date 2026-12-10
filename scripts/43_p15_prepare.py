"""Phase 15 step 1: CHB-MIT data — checksum verification, inventory, annotations, patient-group folds (frozen BEFORE
windowing), windows (F7-T7, 256 -> 173.6 Hz, 4096 / hop 2048, Bonn preprocessing per window), leakage audit.

Outputs (data_root/chbmit): raw -> read-only source link, manifest_sha256.csv, records.csv, seizures.csv,
group_stats.csv, splits/group5.csv (write-once), windows.csv.gz, raw.npy / pre.npy (float32 [N, 4096] memmaps).
Docs: docs/results/chb_{records,seizures,groups,folds,window_counts}.csv, chb_leakage_audit.json,
docs/reports/chb_data_card.md. Resumable: steps whose outputs exist are skipped.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02 import chb  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.data import preprocess  # noqa: E402

cfg = load_config()
C = cfg["chbmit"]
ROOT = chb.chb_root(cfg)
RAW = ROOT / "raw"
RES = docs_root(cfg) / "results"
FS = chb.fs_out(cfg)
W, HOP = C["window"], C["hop"]


def eta(t0, done, total):
    el = time.time() - t0
    rem = el / done * (total - done) if done else 0
    return f"{done}/{total}  elapsed {el / 60:.1f} min  ETA {rem / 60:.1f} min"


# --------------------------------------------------------------------------------------- 1. checksums
def _sha(rel):
    h = hashlib.sha256()
    with open(RAW / rel, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return rel, h.hexdigest(), (RAW / rel).stat().st_size


def verify():
    out = ROOT / "manifest_sha256.csv"
    if out.exists():
        print("checksums: done earlier")
        return
    official = dict(reversed(l.split(maxsplit=1)) for l in (RAW / "SHA256SUMS.txt").read_text().split("\n") if l.strip())
    official = {k.strip(): v for k, v in official.items()}
    stored = (pd.read_csv(C["source_manifest"]).set_index("file").sha256.to_dict() if C["source_manifest"]
              else official)
    rows, t0 = [], time.time()
    with Pool(8) as p:
        for i, (rel, h, n) in enumerate(p.imap_unordered(_sha, sorted(official)), 1):
            rows.append(dict(file=rel, sha256=h, bytes=n, official_ok=h == official[rel], manifest_ok=stored.get(rel) == h))
            if i % 50 == 0 or i == len(official):
                print(f"\r  sha256 {eta(t0, i, len(official))}", end="", flush=True)
    print()
    df = pd.DataFrame(rows).sort_values("file")
    bad = df[~(df.official_ok & df.manifest_ok)]
    if len(bad):
        sys.exit(f"ABORT: checksum mismatch: {bad.file.tolist()[:10]}")
    df.to_csv(out, index=False)
    print(f"checksums: {len(df)} files OK ({df.bytes.sum() / 1e9:.1f} GB), official + stored manifest")


# --------------------------------------------------------------------------------------- 2. inventory
def inventory():
    if (ROOT / "records.csv").exists():
        return pd.read_csv(ROOT / "records.csv"), pd.read_csv(ROOT / "seizures.csv", keep_default_na=False)
    cases = sorted(p.name for p in RAW.iterdir() if p.is_dir() and p.name.startswith("chb"))
    groups = chb.patient_groups(cases, C["same_subject"])
    recs, szs, excl = [], [], []
    for case in cases:
        fs_sum, infos = chb.parse_summary((RAW / case / f"{case}-summary.txt").read_text(errors="replace"))
        in_sum = {r.record for r in infos}
        for edf in sorted((RAW / case).glob("*.edf")):
            if edf.stem not in in_sum:
                excl.append(dict(record=edf.stem, reason="not in summary"))
        seizures, conflicts, kept = {}, {}, []
        for r in infos:
            p = RAW / case / r.file
            if not p.exists():
                excl.append(dict(record=r.record, reason="file missing"))
                continue
            hd = chb.read_edf_header(p)
            ci = chb.find_channel(hd.labels, C["channel"])
            fs = hd.fs[ci] if ci is not None else None
            if ci is None:
                excl.append(dict(record=r.record, reason=f"no {C['channel']}"))
                continue
            if fs != C["fs_in"]:
                excl.append(dict(record=r.record, reason=f"fs {fs}"))
                continue
            wf = p.with_name(p.name + ".seizures")
            wfdb = chb.read_wfdb_seizures(wf, fs) if wf.exists() else None
            sz, cf = chb.reconcile(r.seizures, wfdb)
            seizures[r.record], conflicts[r.record] = sz, cf
            n_in = hd.n_records * hd.samples_per_record[ci]
            kept.append(r)
            recs.append(dict(record=r.record, case=case, patient_group_id=groups[case], file=f"{case}/{r.file}",
                             channel_index=ci, n_in=n_in, duration_s=n_in / fs, n_out=chb.n_resampled(n_in, cfg),
                             timeline_known=r.start_clock_s is not None, n_seizures=len(sz), n_conflicts=len(cf),
                             n_ictal_windows_meta=chb.n_ictal_windows(n_in, sz, cfg)))
            for k, (on, off) in enumerate(sz):
                szs.append(dict(record=r.record, case=case, patient_group_id=groups[case],
                                seizure_uid=f"{r.record}#{k}", onset_s=on, offset_s=off, duration_s=off - on))
        ctx = chb.case_context(kept, seizures, conflicts)
        for row in recs:
            if row["case"] == case:
                row["context"] = json.dumps(ctx[row["record"]])
                row["seizures"] = json.dumps(seizures[row["record"]])
                row["conflicts"] = json.dumps(conflicts[row["record"]])
    R, S = pd.DataFrame(recs), pd.DataFrame(szs)
    R.to_csv(ROOT / "records.csv", index=False)
    S.to_csv(ROOT / "seizures.csv", index=False)
    pd.DataFrame(excl).to_csv(RES / "chb_excluded_records.csv", index=False)
    print(f"inventory: {len(R)} records ({R.duration_s.sum() / 3600:.1f} h), {len(S)} seizures, "
          f"{len(excl)} excluded entries")
    return R, S


# --------------------------------------------------------------------------------------- 3. folds
def folds(R, S):
    out = ROOT / "splits" / "group5.csv"
    st = R.groupby("patient_group_id").agg(cases=("case", lambda c: "|".join(sorted(set(c)))),
                                           n_records=("record", "size"), hours=("duration_s", lambda d: d.sum() / 3600),
                                           n_seizures=("n_seizures", "sum"),
                                           n_ictal_windows=("n_ictal_windows_meta", "sum")).reset_index()
    ict = S.groupby("patient_group_id").duration_s.sum()
    st["ictal_s"] = st.patient_group_id.map(ict).fillna(0.0)
    outer = chb.assign_group_folds(st, C["n_folds"], C["split_seed"])
    st["fold"] = st.patient_group_id.map(outer)
    ft = chb.fold_table(st, outer, C["val_frac"], C["split_seed"])
    chb.check_group_folds(ft)
    if out.exists():
        old = pd.read_csv(out)
        assert old.equals(ft), "frozen split differs from regenerated split"
        print("folds: frozen split reproduced byte-identically")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        ft.to_csv(out, index=False)
        print(f"folds: written {out}")
    st.to_csv(ROOT / "group_stats.csv", index=False)
    st.to_csv(RES / "chb_groups.csv", index=False)
    summ = ft.merge(st[["patient_group_id", "hours", "ictal_s", "n_ictal_windows"]], on="patient_group_id")
    summ.groupby(["fold", "role"]).agg(groups=("patient_group_id", lambda g: "|".join(g)), hours=("hours", "sum"),
                                       ictal_s=("ictal_s", "sum"), ictal_windows=("n_ictal_windows", "sum")
                                       ).reset_index().to_csv(RES / "chb_folds.csv", index=False)
    return ft


# --------------------------------------------------------------------------------------- 4. windows
def _record_windows(row):
    x = chb.read_edf_channel(RAW / row["file"], int(row["channel_index"]))
    y = chb.resample(x, cfg).astype(np.float64)
    assert len(y) == row["n_out"], (row["record"], len(y), row["n_out"])
    st = chb.window_starts(len(y), W, HOP)
    raw = np.stack([y[s:s + W] for s in st]).astype(np.float32) if len(st) else np.zeros((0, W), np.float32)
    pre = np.stack([preprocess(y[s:s + W], cfg) for s in st]).astype(np.float32) if len(st) else raw
    lab, idx = chb.label_windows(st / FS, W / FS, json.loads(row["seizures"]), json.loads(row["context"]),
                                 json.loads(row["conflicts"]), C["buffer_s"])
    flat = np.array([chb.flat_fraction(r) > C["flat_max_fraction"] for r in raw], dtype=bool)
    lab = np.where(flat, chb.FLAT, lab)
    meta = pd.DataFrame(dict(record=row["record"], case=row["case"], patient_group_id=row["patient_group_id"],
                             start=st, start_s=st / FS, end_s=(st + W) / FS, label=lab,
                             seizure_uid=[f"{row['record']}#{k}" if k >= 0 else "" for k in idx],
                             sha256=[chb.window_sha(r) for r in raw]))
    return row["record"], meta, raw, pre


def windows(R, ft):
    wpath = ROOT / "windows.csv.gz"
    if wpath.exists():
        print("windows: done earlier")
        return pd.read_csv(wpath, keep_default_na=False)
    n_per = {r.record: len(chb.window_starts(r.n_out, W, HOP)) for r in R.itertuples()}
    off = dict(zip(R.record, np.concatenate([[0], np.cumsum([n_per[r] for r in R.record])[:-1]])))
    N = sum(n_per.values())
    print(f"windows: {N} windows from {len(R)} records -> 2 x {N * W * 4 / 1e9:.1f} GB memmaps")
    raw_mm = np.lib.format.open_memmap(ROOT / "raw.tmp.npy", mode="w+", dtype=np.float32, shape=(N, W))
    pre_mm = np.lib.format.open_memmap(ROOT / "pre.tmp.npy", mode="w+", dtype=np.float32, shape=(N, W))
    metas, t0 = {}, time.time()
    with Pool(10) as p:
        for i, (rec, meta, raw, pre) in enumerate(p.imap_unordered(_record_windows, R.to_dict("records")), 1):
            o = off[rec]
            assert len(meta) == n_per[rec]
            raw_mm[o:o + len(meta)] = raw
            pre_mm[o:o + len(meta)] = pre
            metas[rec] = meta
            if i % 10 == 0 or i == len(R):
                print(f"\r  records {eta(t0, i, len(R))}", end="", flush=True)
    print()
    raw_mm.flush(), pre_mm.flush()
    del raw_mm, pre_mm
    win = pd.concat([metas[r] for r in R.record], ignore_index=True)
    win.insert(0, "win", np.arange(len(win)))
    win["task_label"] = win.label.map(chb.TASK_LABEL).fillna(-1).astype(int)
    fold_of = ft[ft.role == "test"].set_index("patient_group_id").fold
    win["fold"] = win.patient_group_id.map(fold_of).astype(int)
    pre = np.load(ROOT / "pre.tmp.npy", mmap_mode="r")
    if not np.isfinite(pre[win.index[win.label != chb.FLAT]]).all():
        sys.exit("ABORT: NaN/Inf in preprocessed windows")
    os.replace(ROOT / "raw.tmp.npy", ROOT / "raw.npy")
    os.replace(ROOT / "pre.tmp.npy", ROOT / "pre.npy")
    win.to_csv(wpath, index=False)
    return win


# --------------------------------------------------------------------------------------- 5. audit + card
def audit(win, ft, R, S):
    rep = {}
    for k in range(C["n_folds"]):
        rm = chb.roles(ft, k)
        w = win[win.label != chb.FLAT].assign(role=lambda d: d.patient_group_id.map(rm))
        ids = {r: w.index[w.role == r].to_numpy() for r in ("train", "val", "test")}
        chb.assert_no_group_leak(win, ft, k, ids)
        # near-duplicate: identical raw window hashes inside a role are allowed, across roles not (asserted above)
        rep[k] = dict({r: int(len(v)) for r, v in ids.items()},
                      ictal={r: int((w.loc[v].task_label == 1).sum()) for r, v in ids.items()},
                      groups={r: sorted(set(w.loc[v].patient_group_id)) for r, v in ids.items()},
                      shared_groups=0, shared_records=0, shared_seizures=0, shared_window_hashes=0)
    (RES / "chb_leakage_audit.json").write_text(json.dumps(rep, indent=1))
    cnt = win.groupby(["fold", "patient_group_id", "label"]).size().unstack(fill_value=0).reset_index()
    cnt.to_csv(RES / "chb_window_counts.csv", index=False)
    S.to_csv(RES / "chb_seizures.csv", index=False)
    R.drop(columns=["context", "seizures", "conflicts"]).to_csv(RES / "chb_records.csv", index=False)
    lab = win.label.value_counts()
    sz = S.assign(has_ictal_window=S.seizure_uid.isin(set(win.seizure_uid[win.label == chb.ICTAL])))
    excl = pd.read_csv(RES / "chb_excluded_records.csv")
    card = [
        "# CHB-MIT data card (Phase 15)", "",
        f"Source: PhysioNet CHB-MIT v1.0.0 (ODC-By 1.0), read-only copy; {len(pd.read_csv(ROOT / 'manifest_sha256.csv'))} "
        "files, SHA-256 equal to the official SHA256SUMS.txt and the stored manifest.", "",
        f"- Records used: {len(R)} ({R.duration_s.sum() / 3600:.1f} h), {R.case.nunique()} cases, "
        f"{R.patient_group_id.nunique()} patient groups (chb21 = chb01). Excluded entries: {len(excl)} "
        f"({'; '.join(f'{r}: {n}' for r, n in excl.reason.value_counts().items())}).",
        f"- Channel {C['channel']}; 256 -> {FS:.1f} Hz (polyphase {C['resample_up']}/{C['resample_down']}); window "
        f"{W} samples ({W / FS:.2f} s), hop {HOP}; Bonn preprocessing (0.5-85 Hz, order 4, zero phase) per window.",
        f"- Seizures: {len(S)} (median {S.duration_s.median():.0f} s, IQR {S.duration_s.quantile(.25):.0f}-"
        f"{S.duration_s.quantile(.75):.0f} s); {int(sz.has_ictal_window.sum())} have >= 1 fully-ictal window; "
        f"{int((S.duration_s < C['short_seizure_s']).sum())} are shorter than {C['short_seizure_s']} s.",
        f"- Windows: {len(win)} total; " + ", ".join(f"{k} {v}" for k, v in lab.items()) +
        f". Natural ictal share among task windows: {lab.get('ictal', 0) / (lab.get('ictal', 0) + lab.get('nonictal', 0)):.4f}.",
        f"- Records without clock time (buffer only within the record): {int((~R.timeline_known).sum())}.", "",
        "## Folds (patient groups; frozen before windowing)", "",
        "| fold | role | groups | ictal windows | windows |", "|---|---|---|---|---|"]
    for k, r in rep.items():
        for role in ("train", "val", "test"):
            card.append(f"| {k} | {role} | {', '.join(r['groups'][role])} | {r['ictal'][role]} | {r[role]} |")
    card += ["", "Leakage audit: in every fold, train / val / test share 0 patient groups, 0 records, 0 seizures and 0 "
             "raw-window hashes (`docs/results/chb_leakage_audit.json`)."]
    (docs_root(cfg) / "reports" / "chb_data_card.md").write_text("\n".join(card) + "\n")
    print("audit: no leakage in 5 folds; data card written")


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        RAW.symlink_to(C["source_raw"] or os.environ["EEG02_CHBMIT_SOURCE"], target_is_directory=True)
    print("[1/5] checksums"); verify()
    print("[2/5] inventory"); R, S = inventory()
    print("[3/5] folds"); ft = folds(R, S)
    print("[4/5] windows"); win = windows(R, ft)
    print("[5/5] audit"); audit(win, ft, R, S)

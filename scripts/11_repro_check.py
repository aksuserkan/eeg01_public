"""Phase 8: reproducibility checklist audit (todo.md §9). Read-only over runs/, splits/, cache/; no training.

Writes reports/repro/: splits/ (copy of frozen fold files), common.yaml, run_manifest.csv (seeds, commit, dirty,
epochs per run), checklist.json (each check with pass/fail and counts). Exits non-zero if any check fails.

Checks
 C1 artefacts: every split file copied with SHA-256; every run has config.json/common.yaml/commit/seeds.
 C2 test never used for decisions: log.csv holds only train/val columns; best_epoch == first argmax of
    val_macro_f1; stopping is explained by patience on val (or max_epochs); n_classes is recoverable from train
    labels alone; oof_pred.csv seg_ids == the split's test list.
 C3 one fold per segment: no train/val/test overlap (incl. QC duplicate groups); per repeat the test folds
    partition the protocol's segments; one cached image per seg_id per method/condition.
 C4 noise only on test: d3_pred.csv seg_ids == the fold's test list for every noisy condition.
 C5 same folds/hyperparameters/budget across methods: identical split_seed/train_seed per (P, rep, fold);
    identical cfg['train'] and common.yaml copy for all runs; one configuration per method (no tuning).
 C6 (Phase 16) every Bonn and CHB-MIT run of Phases 9-15: commit recorded and present in git history, log without
    test quantities, best_epoch == first argmax of val_macro_f1, stop explained by patience/max_epochs.
 C7 (Phase 16) selections frozen: every test_pred.json selection hash equals a stored selection file; CHB-MIT leakage
    audit shows no shared group/record/seizure/window; CHB test predictions exist only for c0 or selected candidates.
C1-C5 cover the secondary stage (120 runs; its Connectogram runs now live in runs/{P}/connectogram_v1). Training code
was extended after that stage, so differences from the run commits are recorded, not failed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.noise import N_REALIZATIONS, SNRS_DB, subdir  # noqa: E402
from eeg01.reps import METHODS  # noqa: E402
from eeg01.splits import assert_no_leak, load_split, protocol_frame, split_path  # noqa: E402

PROTOCOLS = ("P3", "P2")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    cfg = load_config()
    root = data_root(cfg)
    docs = docs_root(cfg)
    out = docs / "reports" / "repro"
    (out / "splits").mkdir(parents=True, exist_ok=True)
    reps, K = cfg["splits"]["repeats"], cfg["splits"]["n_folds"]
    patience, max_ep = cfg["train"]["early_stopping_patience"], cfg["train"]["max_epochs"]
    meta = pd.read_csv(root / "bonn" / "meta.csv")
    meta["class2"] = meta["class2"].astype("Int64")
    g = pd.read_csv(root / "bonn" / "qc" / "groups.csv")
    groups = dict(zip(g["seg_id"], g["group"]))
    fails: dict[str, list[str]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)

    # C1 + C3: split files
    split_rows = []
    for P in PROTOCOLS:
        df, _ = protocol_frame(meta, P)
        all_ids = set(df["seg_id"])
        for r in reps:
            test_union: list[str] = []
            for k in range(K):
                p = split_path(cfg, P, r, k)
                dst = out / "splits" / P / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst)
                split_rows.append(dict(protocol=P, rep=r, fold=k, sha256=sha256(p)))
                sp = load_split(cfg, P, r, k)
                try:
                    assert_no_leak(sp, groups)
                except AssertionError as e:
                    fails["C3"].append(f"{P} rep{r} fold{k}: {e}")
                test_union += sp["test"]
                counts["C3_splits_checked"] += 1
            if sorted(test_union) != sorted(all_ids):
                fails["C3"].append(f"{P} rep{r}: test folds do not partition the {len(all_ids)} segments")
    pd.DataFrame(split_rows).to_csv(out / "splits_sha256.csv", index=False)
    shutil.copyfile(Path(cfg["paths"]["code_root"]) / "configs" / "common.yaml", out / "common.yaml")

    # C3: one image per seg_id per method and condition
    conds = ["clean"] + [subdir(s, i) for s in SNRS_DB for i in range(N_REALIZATIONS)]
    for m in METHODS:
        for c in conds:
            d = root / "cache" / m / c
            if not d.exists():
                continue
            stems = [q.stem for q in d.glob("*.png")]
            if len(stems) != len(set(stems)) or not set(stems) <= set(meta["seg_id"]):
                fails["C3"].append(f"cache {m}/{c}: duplicate or unknown seg_id")
            counts["C3_cache_dirs"] += 1

    # per-run checks
    rows, train_cfgs, yaml_hashes = [], set(), set()
    seeds = defaultdict(set)
    ycol = {"P3": "class3", "P2": "class2"}
    mi = meta.set_index("seg_id")
    for P in PROTOCOLS:
        for m in METHODS:
            for r in reps:
                for k in range(K):
                    d = root / "runs" / P / ("connectogram_v1" if m == "connectogram" else m) / f"rep{r}_fold{k}"
                    tag = f"{P}/{m}/rep{r}_fold{k}"
                    need = ["config.json", "common.yaml", "log.csv", "summary.json", "oof_pred.csv", "DONE"]
                    miss = [f for f in need if not (d / f).exists()]
                    if miss:
                        fails["C1"].append(f"{tag}: missing {miss}")
                        continue
                    c = json.loads((d / "config.json").read_text())
                    s = json.loads((d / "summary.json").read_text())
                    sp = load_split(cfg, P, r, k)
                    # C1
                    if not c.get("git", {}).get("commit"):
                        fails["C1"].append(f"{tag}: no commit hash")
                    # C2
                    log = pd.read_csv(d / "log.csv")
                    if set(log.columns) - {"val_loss"} != {"epoch", "train_loss", "val_macro_f1", "val_acc", "epoch_sec"}:
                        fails["C2"].append(f"{tag}: unexpected log columns {list(log.columns)}")
                    v = log["val_macro_f1"].to_numpy()
                    if int(np.argmax(v)) != s["best_epoch"]:
                        fails["C2"].append(f"{tag}: best_epoch {s['best_epoch']} != argmax(val) {np.argmax(v)}")
                    by_patience = s["stop_epoch"] - s["best_epoch"] == patience
                    by_max = s["n_epochs_run"] == max_ep
                    if not (by_patience or by_max):
                        fails["C2"].append(f"{tag}: stop not explained by val patience/max_epochs")
                    ytr = mi.loc[sp["train"], ycol[P]].astype(int)
                    yte = mi.loc[sp["test"], ycol[P]].astype(int)
                    if ytr.max() < yte.max() or ytr.nunique() != yte.nunique():
                        fails["C2"].append(f"{tag}: n_classes not recoverable from train labels")
                    oof = pd.read_csv(d / "oof_pred.csv")
                    if list(oof["seg_id"]) != sp["test"]:
                        fails["C2"].append(f"{tag}: oof seg_ids != split test list")
                    # C4
                    p3 = d / "d3_pred.csv"
                    if p3.exists():
                        d3 = pd.read_csv(p3)
                        for (snr, real), gdf in d3.groupby(["snr", "realization"]):
                            if sorted(gdf["seg_id"]) != sorted(sp["test"]):
                                fails["C4"].append(f"{tag}: {snr}/{real} seg_ids != test list")
                            counts["C4_conditions_checked"] += 1
                    else:
                        fails["C4"].append(f"{tag}: d3_pred.csv missing")
                    # C5
                    seeds[(P, r, k)].add((c["split_seed"], c["train_seed"]))
                    train_cfgs.add(json.dumps(c["cfg"]["train"], sort_keys=True))
                    yaml_hashes.add(sha256(d / "common.yaml"))
                    rows.append(dict(protocol=P, method=m, rep=r, fold=k, split_seed=c["split_seed"],
                                     train_seed=c["train_seed"], commit=c["git"]["commit"], dirty=c["git"]["dirty"],
                                     best_epoch=s["best_epoch"], n_epochs_run=s["n_epochs_run"],
                                     stopped_by="patience" if by_patience else "max_epochs",
                                     best_val_macro_f1=s["best_val_macro_f1"], n_train=s["n_train"],
                                     n_val=s["n_val"], n_test=s["n_test"]))
    man = pd.DataFrame(rows)
    man.to_csv(out / "run_manifest.csv", index=False)
    for key, v in seeds.items():
        if len(v) != 1:
            fails["C5"].append(f"{key}: seeds differ across methods {v}")
        elif next(iter(v)) != (key[1], cfg["train"]["seed_base"] + key[1]):
            fails["C5"].append(f"{key}: unexpected seeds {v}")
    if len(train_cfgs) != 1:
        fails["C5"].append(f"{len(train_cfgs)} distinct train configs")
    if len(yaml_hashes) != 1:
        fails["C5"].append(f"{len(yaml_hashes)} distinct common.yaml copies")
    if json.loads(next(iter(train_cfgs))) != cfg["train"]:
        fails["C5"].append("run train config differs from current configs/common.yaml")

    # C1: runs flagged dirty (untracked eval scripts during Phase 4) -> training code must equal the run commit
    train_paths = ["src/eeg01/train.py", "src/eeg01/data.py", "src/eeg01/reps", "src/eeg01/splits.py",
                   "src/eeg01/config.py", "configs", "scripts/03_cache.py", "scripts/04_train.py"]
    code = Path(cfg["paths"]["code_root"])
    # Runs record the commit of the private history; the released history was rewritten (Methods). The map
    # docs/reports/repro/commit_map.csv translates recorded hashes to released ones (identity if absent).
    cmap_f = docs / "reports" / "repro" / "commit_map.csv"
    cmap = dict(pd.read_csv(cmap_f, usecols=[0, 1]).itertuples(index=False)) if cmap_f.exists() else {}
    rel = lambda c_: cmap.get(c_, c_)  # noqa: E731
    train_code_diff = {}
    for cm in man["commit"].unique():
        r_ = subprocess.run(["git", "diff", "--stat", rel(cm), "HEAD", "--", *train_paths], cwd=code,
                            capture_output=True, text=True, check=True)
        train_code_diff[cm] = r_.stdout.strip()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=code, capture_output=True, text=True).stdout.strip()

    # C6 + C7: all later runs (Phases 9-15)
    ext, known = [], set(subprocess.run(["git", "rev-list", "--all"], cwd=code, capture_output=True, text=True,
                                        check=True).stdout.split())
    sel_hash = {sha256(docs / "results" / f) for f in ("lr_selection.json", "ablation_selected.json", "chb_selected.json")}
    for f in sorted([*(root / "runs").glob("P[23]/*/rep*/summary.json"), *(root / "runs" / "CHB").glob("*/fold*/summary.json")]):
        d, s = f.parent, json.loads(f.read_text())
        tag = str(d.relative_to(root / "runs"))
        log = pd.read_csv(d / "log.csv")
        if any("test" in c_ for c_ in log.columns):
            fails["C6"].append(f"{tag}: test column in log")
        if int(np.argmax(log["val_macro_f1"].to_numpy())) != s["best_epoch"]:
            fails["C6"].append(f"{tag}: best_epoch is not the first validation maximum")
        if not (s["n_epochs_run"] - 1 - s["best_epoch"] == patience or s["n_epochs_run"] == max_ep):
            fails["C6"].append(f"{tag}: stop not explained")
        g_ = json.loads((d / "config.json").read_text()).get("git", {})
        if rel(g_.get("commit")) not in known:
            fails["C6"].append(f"{tag}: commit missing or not in history")
        tp = d / "test_pred.json"
        if tp.exists():
            tj = json.loads(tp.read_text())
            h = tj.get("selection_sha256") or tj.get("lr_selection_sha256")
            counts["C7_hashes_checked"] += 1
            if h not in sel_hash:
                fails["C7"].append(f"{tag}: selection hash does not match a stored file")
        ext.append(dict(run=tag, commit=g_.get("commit"), dirty=g_.get("dirty"), train_seed=s.get("train_seed"),
                        lr=s.get("lr"), best_epoch=s["best_epoch"], n_epochs_run=s["n_epochs_run"],
                        best_val_macro_f1=s["best_val_macro_f1"]))
    ext = pd.DataFrame(ext)
    ext.to_csv(out / "run_manifest_all.csv", index=False)
    counts["C6_runs"] = len(ext)
    counts["C6_dirty"] = int(ext["dirty"].fillna(False).astype(bool).sum())
    for k, v in json.loads((docs / "results" / "chb_leakage_audit.json").read_text()).items():
        bad = {a: b for a, b in v.items() if a.startswith("shared") and b}
        if bad:
            fails["C7"].append(f"CHB fold {k}: {bad}")
    chosen = {(c_["method"], c_["fold"], c_["selected"])
              for c_ in json.loads((docs / "results" / "chb_selected.json").read_text())["cells"]}
    for f in (root / "runs" / "CHB").glob("*/fold*/test_pred.npz"):
        m_, cid = f.parent.parent.name.rsplit("_", 1)
        k_ = int(f.parent.name.split("_")[0][4:])
        if cid != "c0" and (m_, k_, cid) not in chosen:
            fails["C7"].append(f"CHB test prediction for an unselected candidate: {f.parent}")

    checks = {
        "C6": "all Phase 9-15 runs: commit recorded, logs free of test data, selection and stopping on validation",
        "C7": "selection files frozen before test predictions (hash match); CHB-MIT folds disjoint",
        "C1": "fold files, seeds, config and commit hash archived in reports/repro",
        "C2": "test fold never used for any decision (from logs)",
        "C3": "all derivatives of a segment in one fold (asserted)",
        "C4": "noise only on test segments (asserted)",
        "C5": "same folds, hyperparameters and tuning budget across methods",
    }
    res = dict(
        checks={c: dict(desc=t, passed=not fails[c], failures=fails[c]) for c, t in checks.items()},
        counts=dict(counts, runs=len(man), split_files=len(split_rows)),
        commits=sorted(man["commit"].unique().tolist()),
        any_dirty=bool(man["dirty"].any()),
        n_dirty=int(man["dirty"].sum()),
        audit_head=head,
        training_code_diff_vs_run_commit=train_code_diff,
        stopped_by=man["stopped_by"].value_counts().to_dict(),
        n_train_configs=len(train_cfgs),
    )
    (out / "checklist.json").write_text(json.dumps(res, indent=1))
    for c, v in res["checks"].items():
        print(c, "PASS" if v["passed"] else "FAIL", v["desc"], *v["failures"][:5], sep="  ")
    print("counts", res["counts"], "commits", res["commits"], "dirty", res["any_dirty"], res["stopped_by"])
    sys.exit(0 if all(v["passed"] for v in res["checks"].values()) else 1)


if __name__ == "__main__":
    main()

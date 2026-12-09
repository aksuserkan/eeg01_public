"""Phase 13 final (`tuned`) arm. Runs only after ablation_selected.json exists (its sha256 is checked).

--train   : retrain the selected candidate of every (protocol, method, rep, fold) with t = 1, 2 (train_only; c0 runs
            are the Phase 9 ones and are reused). Parallel via --worker/--n-workers; progress + ETA in logs.
--predict : test predictions (each records the selection sha256 in test_pred.json) for the tuned arm (t = 0, 1, 2) and,
            descriptively, for every search candidate at t = 0.
--prune   : delete best.pt of search runs (t = 0, c1-c6) that were not selected for their cell, after their test
            prediction exists (pre-registration §7). Logs, summaries and predictions are kept.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import data_root, docs_root, load_config  # noqa: E402
from eeg02.train import is_done, is_trained, predict_test, run_dir, run_fold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", action="store_true")
ap.add_argument("--predict", action="store_true")
ap.add_argument("--prune", action="store_true")
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--n-workers", type=int, default=1)
a = ap.parse_args()
cfg = load_config()
LR = cfg["train"]["lr"]
f = docs_root(cfg) / "results" / "ablation_selected.json"
sha = hashlib.sha256(f.read_bytes()).hexdigest()
recorded = (f.parent / "ablation_selected.sha256").read_text().split()[0]
assert sha == recorded, "ablation_selected.json changed after it was written"
sel = json.loads(f.read_text())
cells = sel["cells"]
print(f"selection sha256={sha}, written {sel['written_utc']}, {len(cells)} cells")


def rd(c, cid, t):
    return run_dir(cfg, c["protocol"], p13.run_name(c["method"], cid), c["rep"], c["fold"], LR, t)


if a.train:
    jobs = [(c, t) for t in (1, 2) for c in cells if c["selected"] != "c0"]
    for c in cells:                                    # c0 selected -> Phase 9 runs must exist
        if c["selected"] == "c0":
            assert all(is_done(rd(c, "c0", t)) for t in (0, 1, 2)), c
    pending = [j for j in jobs if not is_trained(rd(j[0], j[0]["selected"], j[1]))]
    mine = pending[a.worker::a.n_workers]
    prog = data_root(cfg) / "logs" / f"phase13_final_w{a.worker}.json"
    print(f"{len(jobs)} final runs, {len(pending)} pending; worker {a.worker}/{a.n_workers}: {len(mine)}", flush=True)
    t0 = time.time()
    for i, (c, t) in enumerate(mine):
        name = p13.run_name(c["method"], c["selected"])
        s = run_fold(cfg, c["protocol"], name, c["rep"], c["fold"], lr=LR, t=t, train_only=True)
        el = time.time() - t0
        eta = el / (i + 1) * (len(mine) - i - 1)
        prog.write_text(json.dumps(dict(worker=a.worker, done=i + 1, total=len(mine), elapsed_s=el, eta_s=eta)))
        print(f"[{i+1}/{len(mine)}] {c['protocol']} {name:20s} rep{c['rep']} f{c['fold']} t{t} "
              f"valF1={s['best_val_macro_f1']:.3f} | {el/60:5.1f}m, ETA {eta/60:5.1f}m", flush=True)

if a.predict:
    todo = [(c, c["selected"], t) for c in cells for t in (0, 1, 2)]
    todo += [(c, cid, 0) for c in cells for cid in p13.CIDS if cid != c["selected"]]
    n, t0 = 0, time.time()
    for i, (c, cid, t) in enumerate(todo):
        d = rd(c, cid, t)
        if not is_done(d):
            predict_test(cfg, c["protocol"], p13.run_name(c["method"], cid), c["rep"], c["fold"], LR, t, sha)
            n += 1
        if (i + 1) % 200 == 0:
            print(f"{i+1}/{len(todo)} ({n} new), {time.time()-t0:4.0f}s", flush=True)
    print(f"test predictions ensured for {len(todo)} runs ({n} new)")

if a.prune:
    freed, n = 0, 0
    for c in cells:
        for cid in p13.CIDS[1:]:
            if cid == c["selected"]:
                continue
            d = rd(c, cid, 0)
            ck = d / "best.pt"
            if ck.exists():
                assert is_done(d) and (d / "oof_pred.csv").exists(), d
                freed += ck.stat().st_size; n += 1
                ck.unlink()
                (d / "PRUNED").write_text("best.pt deleted after test prediction (pre-registration §7)\n")
    print(f"pruned {n} checkpoints, {freed / 2**30:.1f} GiB freed")

"""Phase 13 search: train candidates c1-c6 of every method, t = 0, lr = 1e-4, train_only (test NEVER loaded).

6 methods x 6 candidates x {P3, P2} x 15 split-folds = 1080 runs; c0 = existing Phase 9 `fixed`-arm runs.
Resumable (TRAINED/DONE markers). Parallel: --worker i --n-workers n. Progress (done/total, ETA) printed and written
to logs/phase13_progress_w{i}.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import data_root, load_config  # noqa: E402
from eeg02.train import is_trained, run_dir, run_fold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocols", nargs="+", default=["P3", "P2"])
ap.add_argument("--methods", nargs="+", default=p13.METHODS)
ap.add_argument("--cids", nargs="+", default=p13.CIDS[1:])
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--n-workers", type=int, default=1)
ap.add_argument("--max-epochs", type=int, default=None, help="smoke test only")
ap.add_argument("--out-root", default=None, help="smoke test only: write runs elsewhere")
a = ap.parse_args()
cfg = load_config()
LR = cfg["train"]["lr"]
jobs = [(P, p13.run_name(m, c), r, k) for r in cfg["splits"]["repeats"] for k in range(cfg["splits"]["n_folds"])
        for P in a.protocols for m in a.methods for c in a.cids]
assert all(n.startswith("p13_") for _, n, _, _ in jobs), "c0 is reused, never retrained"
out = (lambda j: Path(a.out_root) / j[0] / j[1] / f"rep{j[2]}_fold{j[3]}") if a.out_root else \
      (lambda j: run_dir(cfg, j[0], j[1], j[2], j[3], LR, 0))
pending = [j for j in jobs if not is_trained(out(j))]
mine = pending[a.worker::a.n_workers]
prog = data_root(cfg) / "logs" / f"phase13_progress_w{a.worker}.json"
prog.parent.mkdir(parents=True, exist_ok=True)
print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already trained, {len(pending)} pending; "
      f"worker {a.worker}/{a.n_workers}: {len(mine)}", flush=True)
t0 = time.time()
for i, (P, name, r, k) in enumerate(mine):
    s = run_fold(cfg, P, name, r, k, lr=LR, t=0, train_only=True, max_epochs=a.max_epochs,
                 out_dir=out((P, name, r, k)) if a.out_root else None)
    if s["best_val_macro_f1"] < 0.33 and s["n_epochs_run"] >= 11:
        print(f"WARNING: val F1 < 0.33 for {(P, name, r, k)}", flush=True)
    el = time.time() - t0
    eta = el / (i + 1) * (len(mine) - i - 1)
    prog.write_text(json.dumps(dict(worker=a.worker, done=i + 1, total=len(mine), elapsed_s=el, eta_s=eta,
                                    last=[P, name, r, k], updated=time.strftime("%H:%M:%S"))))
    print(f"[{i+1}/{len(mine)}] {P} {name:20s} rep{r} f{k} ep={s['n_epochs_run']:2d} "
          f"valF1={s['best_val_macro_f1']:.3f} {s['total_train_sec']:4.0f}s | {el/60:5.1f}m, ETA {eta/60:5.1f}m",
          flush=True)

"""Phase 9 training grid (train only, NO test prediction; resumable via TRAINED/DONE markers).

6 methods x {P3,P2} x lr {1e-4,3e-4,1e-3} x rep {0,1,2} x fold 0-4 x train seed t {0,1,2}.
Existing Phase 4 runs (nvg/hvg/rp, lr=1e-4, t=0) are reused as-is (DONE). Test predictions are made only after
lr selection (scripts/18_p9_select.py).

Parallel workers: --worker i --n-workers n runs every n-th pending job. Progress (done/total, rate, ETA) is printed
and written to logs/phase9_progress_w{i}.json; `python scripts/17b_p9_status.py` summarizes all workers.
Example: python scripts/17_p9_train.py --worker 0 --n-workers 3
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02.config import data_root, load_config  # noqa: E402
from eeg02.train import LR_GRID, is_trained, run_dir, run_fold  # noqa: E402

ALL_METHODS = ["connectogram", "nvg", "hvg", "rp", "stft", "resnet1d"]

ap = argparse.ArgumentParser()
ap.add_argument("--protocols", nargs="+", default=["P3", "P2"])
ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
ap.add_argument("--lrs", nargs="+", type=float, default=list(LR_GRID))
ap.add_argument("--reps", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--n-workers", type=int, default=1)
ap.add_argument("--max-epochs", type=int, default=None, help="smoke test only")
ap.add_argument("--out-root", default=None, help="smoke test only: write runs elsewhere")
a = ap.parse_args()
cfg = load_config()
jobs = [(P, m, lr, r, k, t) for t in a.seeds for r in a.reps for P in a.protocols for m in a.methods
        for lr in a.lrs for k in a.folds]
if a.out_root:
    out = lambda j: Path(a.out_root) / j[0] / f"{j[1]}_lr{j[2]:.0e}" / f"rep{j[3]}_fold{j[4]}_t{j[5]}"  # noqa: E731
else:
    out = lambda j: run_dir(cfg, j[0], j[1], j[3], j[4], j[2], j[5])  # noqa: E731
pending = [j for j in jobs if not is_trained(out(j))]
mine = pending[a.worker::a.n_workers]
prog = data_root(cfg) / "logs" / f"phase9_progress_w{a.worker}.json"
prog.parent.mkdir(parents=True, exist_ok=True)
print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already trained, {len(pending)} pending; "
      f"worker {a.worker}/{a.n_workers}: {len(mine)}", flush=True)
t0 = time.time()
for i, (P, m, lr, r, k, t) in enumerate(mine):
    s = run_fold(cfg, P, m, r, k, lr=lr, t=t, train_only=True, max_epochs=a.max_epochs,
                 out_dir=out((P, m, lr, r, k, t)) if a.out_root else None)
    if s["best_val_macro_f1"] < 0.33 and s["n_epochs_run"] >= 11:
        print(f"WARNING: val F1 < 0.33 for {(P, m, lr, r, k, t)}", flush=True)
    el = time.time() - t0
    eta = el / (i + 1) * (len(mine) - i - 1)
    prog.write_text(json.dumps(dict(worker=a.worker, done=i + 1, total=len(mine), elapsed_s=el, eta_s=eta,
                                    last=[P, m, lr, r, k, t], updated=time.strftime("%H:%M:%S"))))
    print(f"[{i+1}/{len(mine)}] {P} {m:12s} lr={lr:.0e} rep{r} f{k} t{t} ep={s['n_epochs_run']:2d} "
          f"valF1={s['best_val_macro_f1']:.3f} {s['total_train_sec']:4.0f}s | {el/60:5.1f}m, ETA {eta/60:5.1f}m",
          flush=True)

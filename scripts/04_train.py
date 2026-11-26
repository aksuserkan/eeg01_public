"""D1 eğitimi (resumable). Örn: python scripts/04_train.py --protocols P3 --methods connectogram --reps 0 --folds 0"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02.config import load_config  # noqa: E402
from eeg02.train import is_done, run_dir, run_fold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocols", nargs="+", default=["P3", "P2"])
ap.add_argument("--methods", nargs="+", default=["connectogram", "nvg", "hvg", "rp"])
ap.add_argument("--reps", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
cfg = load_config()
jobs = [(p, m, r, k) for r in a.reps for p in a.protocols for m in a.methods for k in a.folds]
todo = [j for j in jobs if a.force or not is_done(run_dir(cfg, *j))]
print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
t0 = time.time()
for i, j in enumerate(todo):
    s = run_fold(cfg, *j, force=a.force)
    el = time.time() - t0
    eta = el / (i + 1) * (len(todo) - i - 1)
    print(f"[{i+1}/{len(todo)}] {j} ep={s['n_epochs_run']} best={s['best_epoch']} valF1={s['best_val_macro_f1']:.4f} "
          f"{s['total_train_sec']:.0f}s | elapsed {el/60:.1f}m ETA {eta/60:.1f}m", flush=True)

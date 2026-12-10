"""Phase 15 training (train_only: test windows are never loaded here). Resumable; shard with --worker/--workers.

--stage frozen  arm bonn_frozen: c0, t in {0,1,2}, 6 methods x 5 folds = 90 runs
--stage search  arm chb_tuned search: c1-c6, t = 0 (c0 t = 0 is the frozen run), 180 runs
--stage final   arm chb_tuned final: selected candidate (docs/results/chb_selected.json), t in {1,2}; c0 -> reused
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02 import chb  # noqa: E402
from eeg02 import chb_train as ct  # noqa: E402
from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402

cfg = load_config()
K = cfg["chbmit"]["n_folds"]


def jobs(stage: str) -> list[tuple]:
    if stage == "frozen":
        return [(m, "c0", k, t) for t in (0, 1, 2) for k in range(K) for m in chb.METHODS]
    if stage == "search":
        return [(m, c, k, 0) for k in range(K) for m in chb.METHODS for c in p13.CIDS[1:]]
    sel = json.loads((docs_root(cfg) / "results" / "chb_selected.json").read_text())
    return [(c["method"], c["selected"], c["fold"], t) for t in (1, 2) for c in sel["cells"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["frozen", "search", "final"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    js = jobs(a.stage)[a.worker::a.workers]
    pend = [j for j in js if not (ct.run_dir(cfg, *j) / "TRAINED").exists()]
    print(f"stage {a.stage} worker {a.worker}/{a.workers}: {len(js)} jobs, {len(pend)} pending", flush=True)
    t0 = time.time()
    for i, (m, c, k, t) in enumerate(pend, 1):
        s = ct.run(cfg, m, c, k, t, max_epochs=a.max_epochs)
        el = time.time() - t0
        print(f"[{i}/{len(pend)}] {m} {c} fold{k} t{t}: val F1 {s['best_val_macro_f1']:.3f} ep {s['n_epochs_run']} "
              f"{s['total_train_sec']:.0f}s | elapsed {el / 60:.1f} min ETA {el / i * (len(pend) - i) / 60:.1f} min",
              flush=True)


if __name__ == "__main__":
    main()

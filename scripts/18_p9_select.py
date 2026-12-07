"""Phase 9 lr selection (validation only) and deferred test prediction.

For every (protocol, method, rep, fold, t): among lr in {1e-4, 3e-4, 1e-3} pick max internal-val macro-F1;
ties -> min weighted val CE loss (at the best epoch); remaining ties -> smallest lr. Inputs are ONLY summary.json
(best_val_macro_f1, best_val_loss) and, for reused Phase 4 runs without a val loss, val_eval.json (computed from
best.pt on the val split only). oof_pred.csv / test files are never opened here before selection is written.

Then docs/results/lr_selection.json is written, its sha256 computed, and only afterwards test predictions are made
for the selected run and the fixed-arm run (lr=1e-4) of every cell; each run records the sha256 (test_pred.json).
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.train import LR_GRID, backfill_val_loss, git_info, is_trained, predict_test, run_dir  # noqa: E402

METHODS = ["connectogram", "nvg", "hvg", "rp", "stft", "resnet1d"]
cfg = load_config()
FIXED = cfg["train"]["lr"]


def val_record(P, m, r, k, lr, t):
    d = run_dir(cfg, P, m, r, k, lr, t)
    assert is_trained(d), f"missing run {d}"
    s = json.loads((d / "summary.json").read_text())
    if "best_val_loss" not in s:                      # reused Phase 4 run
        v = backfill_val_loss(cfg, P, m, r, k, lr, t)
        assert abs(v["val_macro_f1"] - s["best_val_macro_f1"]) < 1e-9, (d, v, s["best_val_macro_f1"])
        s["best_val_loss"] = v["val_loss"]
    return dict(lr=lr, val_macro_f1=float(s["best_val_macro_f1"]), val_loss=float(s["best_val_loss"]))


cells = []
for P in ("P3", "P2"):
    for m in METHODS:
        for r in cfg["splits"]["repeats"]:
            for k in range(cfg["splits"]["n_folds"]):
                for t in (0, 1, 2):
                    cand = [val_record(P, m, r, k, lr, t) for lr in LR_GRID]
                    best = sorted(cand, key=lambda c: (-c["val_macro_f1"], c["val_loss"], c["lr"]))[0]
                    tie_f1 = sum(c["val_macro_f1"] == best["val_macro_f1"] for c in cand) > 1
                    cells.append(dict(protocol=P, method=m, rep=r, fold=k, t=t, selected_lr=best["lr"],
                                      tie_on_val_f1=tie_f1, candidates=cand))
sel = dict(rule="max val macro-F1; tie -> min weighted val CE; tie -> smallest lr", lr_grid=list(LR_GRID),
           fixed_lr=FIXED, git=git_info(cfg), cells=cells)
out = docs_root(cfg) / "results" / "lr_selection.json"
out.write_text(json.dumps(sel, indent=1))
sha = hashlib.sha256(out.read_bytes()).hexdigest()
print(f"lr_selection.json written ({len(cells)} cells), sha256={sha}")

# --- only now: test predictions (selected + fixed arm) ---
n = 0
for c in cells:
    for lr in {c["selected_lr"], FIXED}:
        predict_test(cfg, c["protocol"], c["method"], c["rep"], c["fold"], lr, c["t"], sha)
        n += 1
print(f"test predictions ensured for {n} runs")

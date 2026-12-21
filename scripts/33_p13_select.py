"""Phase 13 selection (validation only). Writes docs/results/ablation_trials.csv and ablation_selected.json.

Per (protocol, method, rep, fold): among c0..c6 (t = 0, lr = 1e-4) pick max internal-val macro-F1; ties -> min
weighted val CE (best epoch); remaining ties -> lowest candidate index. Inputs are only summary.json and, for Phase 4
c0 runs without a val loss, val_eval.json (computed from best.pt on the val split). No test file is opened; the trial
table has no test field (asserted). The selection file carries a UTC timestamp, the pre-registration commit and the
time of the newest search run, and its sha256 is printed (used by 34_p13_final.py).
"""
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from eeg01 import phase13 as p13  # noqa: E402
from eeg01.config import docs_root, load_config  # noqa: E402
from eeg01.train import backfill_val_loss, git_info, is_trained, run_dir  # noqa: E402

cfg = load_config()
LR = cfg["train"]["lr"]
RES = docs_root(cfg) / "results"
out = RES / "ablation_selected.json"
if out.exists():
    sys.exit(f"{out} exists: selection is written once (delete only if no final run / test prediction was made)")


def val_record(P, m, cid, r, k):
    d = run_dir(cfg, P, p13.run_name(m, cid), r, k, LR, 0)
    assert is_trained(d), f"missing run {d}"
    s = json.loads((d / "summary.json").read_text())
    if "best_val_loss" not in s:                      # reused Phase 4 run (c0 of nvg/hvg/rp)
        v = backfill_val_loss(cfg, P, m, r, k, LR, 0)
        assert abs(v["val_macro_f1"] - s["best_val_macro_f1"]) < 1e-9, (d, v, s["best_val_macro_f1"])
        s["best_val_loss"] = v["val_loss"]
    return dict(protocol=P, method=m, cid=cid, label=p13.LABELS[m][p13.CIDS.index(cid)],
                factor=p13.FACTOR[m][p13.CIDS.index(cid)], rep=r, fold=k, run_dir=str(d),
                val_macro_f1=float(s["best_val_macro_f1"]), val_loss=float(s["best_val_loss"]),
                best_epoch=s["best_epoch"], n_epochs_run=s["n_epochs_run"], train_sec=s["total_train_sec"],
                mtime=(d / "summary.json").stat().st_mtime)


rows = [val_record(P, m, c, r, k) for P in ("P3", "P2") for m in p13.METHODS for c in p13.CIDS
        for r in cfg["splits"]["repeats"] for k in range(cfg["splits"]["n_folds"])]
tr = pd.DataFrame(rows)
assert not any("test" in c.lower() for c in tr.columns), "search records must not contain test fields"
last_trial = tr[tr.cid != "c0"].mtime.max()
tr.drop(columns="mtime").to_csv(RES / "ablation_trials.csv", index=False)

cells, stab = [], []
for (P, m, r, k), g in tr.groupby(["protocol", "method", "rep", "fold"], sort=False):
    g = g.assign(ci=g.cid.map(p13.CIDS.index)).sort_values(["val_macro_f1", "val_loss", "ci"],
                                                           ascending=[False, True, True])
    best = g.iloc[0]
    cells.append(dict(protocol=P, method=m, rep=int(r), fold=int(k), selected=best.cid,
                      tie_on_val_f1=int((g.val_macro_f1 == best.val_macro_f1).sum()),
                      candidates={c.cid: dict(val_macro_f1=c.val_macro_f1, val_loss=c.val_loss)
                                  for c in g.sort_values("ci").itertuples()}))
for P in ("P3", "P2"):
    for m in p13.METHODS:
        cnt = Counter(c["selected"] for c in cells if c["protocol"] == P and c["method"] == m)
        mode, n = sorted(cnt.items(), key=lambda kv: (-kv[1], p13.CIDS.index(kv[0])))[0]
        stab.append(dict(protocol=P, method=m, modal=mode, modal_label=p13.LABELS[m][p13.CIDS.index(mode)],
                         modal_share=n / sum(cnt.values()), histogram={c: cnt.get(c, 0) for c in p13.CIDS}))

prereg = subprocess.run(["git", "-C", cfg["paths"]["code_root"], "log", "-1", "--format=%H", "--",
                         "docs/reports/preregistration_phase13.md"], capture_output=True, text=True).stdout.strip()
sel = dict(rule="max val macro-F1; tie -> min weighted val CE; tie -> lowest candidate index (c0 first)",
           written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           last_search_run_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(last_trial)),
           preregistration_commit=prereg, git=git_info(cfg), lr=LR, n_candidates=p13.N_CAND,
           candidates={m: {c: dict(p13.params(m, c), label=p13.LABELS[m][i]) for i, c in enumerate(p13.CIDS)}
                       for m in p13.METHODS},
           stability=stab, cells=cells)
assert time.time() > last_trial
out.write_text(json.dumps(sel, indent=1, default=str))
sha = hashlib.sha256(out.read_bytes()).hexdigest()
(RES / "ablation_selected.sha256").write_text(f"{sha}  ablation_selected.json\n")
print(f"ablation_selected.json written ({len(cells)} cells), sha256={sha}")
pd.set_option("display.width", 200)
print(pd.DataFrame(stab).to_string(index=False))

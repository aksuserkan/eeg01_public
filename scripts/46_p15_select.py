"""Phase 15: chb_tuned candidate selection from inner-validation summaries only (no test file exists yet).

Per (method, fold): among c0-c6 at t = 0, max val macro-F1 -> min weighted val CE -> lowest candidate index.
Writes docs/results/chb_selected.json once (refuses to overwrite a different selection) and its sha256.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02 import chb  # noqa: E402
from eeg02 import chb_train as ct  # noqa: E402
from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.train import git_info  # noqa: E402

cfg = load_config()
K = cfg["chbmit"]["n_folds"]
out = docs_root(cfg) / "results" / "chb_selected.json"

assert not list((ct.run_dir(cfg, "x", "c0", 0, 0).parents[1]).glob("*/*/test_pred.npz")), "test predictions exist"
cells = []
for m in chb.METHODS:
    for k in range(K):
        cand = []
        for i, c in enumerate(p13.CIDS):
            d = ct.run_dir(cfg, m, c, k, 0)
            assert (d / "TRAINED").exists(), f"missing {d}"
            s = json.loads((d / "summary.json").read_text())
            cand.append(dict(cid=c, index=i, val_macro_f1=s["best_val_macro_f1"], val_loss=s["best_val_loss"]))
        best = sorted(cand, key=lambda c: (-c["val_macro_f1"], c["val_loss"], c["index"]))[0]
        cells.append(dict(method=m, fold=k, selected=best["cid"],
                          tie_on_val_f1=sum(c["val_macro_f1"] == best["val_macro_f1"] for c in cand) > 1,
                          candidates=cand))
sel = dict(rule="max inner-val macro-F1; tie -> min weighted val CE; tie -> lowest candidate index (t = 0)",
           written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), git=git_info(cfg), cells=cells)
if out.exists():
    old = json.loads(out.read_text())
    assert [(c["method"], c["fold"], c["selected"]) for c in old["cells"]] == \
           [(c["method"], c["fold"], c["selected"]) for c in cells], "selection differs from the written file"
    print("selection exists and is unchanged")
else:
    out.write_text(json.dumps(sel, indent=1))
sha = hashlib.sha256(out.read_bytes()).hexdigest()
(out.with_suffix(".sha256")).write_text(sha + "\n")
for m in chb.METHODS:
    print(m, [c["selected"] for c in cells if c["method"] == m])
print("sha256", sha)

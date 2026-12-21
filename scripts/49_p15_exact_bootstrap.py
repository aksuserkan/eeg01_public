"""Phase 15 post-hoc robustness check (not pre-registered; registered outputs of script 48 are left untouched).

Script 48 bootstraps AUPRC from 4096 quantile bins per model; at 0.2 % prevalence the top bins are too coarse. Here
the same 2000 patient-group resamples (same seed) are scored with the exact, tie-aware average precision. Also
written: mean of the five per-fold APs (no pooling of scores across fold models) and leave-one-group-out range.

Output: docs/results/chb_auprc_exact{,_contrasts,_seed}.csv, chb_auprc_exact_rank.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
from sklearn.metrics import average_precision_score as ap_score  # noqa: E402

from eeg01 import chb  # noqa: E402
from eeg01 import chb_train as ct  # noqa: E402
from eeg01.config import docs_root, load_config  # noqa: E402
from eeg01.stats import holm  # noqa: E402

cfg = load_config()
C, M, ARMS, RES = cfg["chbmit"], chb.METHODS, chb.ARMS, docs_root(cfg) / "results"
SEL = {(c["method"], c["fold"]): c["selected"]
       for c in json.loads((RES / "chb_selected.json").read_text())["cells"]}
win = ct.windows(cfg)
task = win[win.task_label >= 0]
y, fold = task.task_label.to_numpy(), task.fold.to_numpy()
GROUPS = sorted(win.patient_group_id.unique())
G = len(GROUPS)
g = task.patient_group_id.map({x: i for i, x in enumerate(GROUPS)}).to_numpy()
rng = np.random.default_rng(C["boot_seed"])
WB = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(C["n_boot"])]).astype(float)


def one(a, m, t):
    q = []
    for k in range(C["n_folds"]):
        z = np.load(ct.run_dir(cfg, m, "c0" if a == "bonn_frozen" else SEL[(m, k)], k, t) / "test_pred.npz")
        q.append(pd.Series(z["p_ictal"], index=z["win"]))
    p = pd.concat(q).loc[task.win].to_numpy()
    o = np.argsort(-p, kind="stable")
    ps, ys, gs = p[o], y[o], g[o]
    ends = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]          # last index of each tie block
    pos = np.flatnonzero(ys)
    e = ends[np.searchsorted(ends, pos)]
    n_all = np.stack([np.cumsum(gs == i)[e] for i in range(G)], 1)
    n_pos = np.stack([np.cumsum((gs == i) & (ys == 1))[e] for i in range(G)], 1)
    w = WB[:, gs[pos]]
    prec = (WB @ n_pos.T) / np.maximum(WB @ n_all.T, 1e-12)
    boot = (w * prec).sum(1) / w.sum(1)
    exact = ap_score(y, p)
    assert abs((n_pos.sum(1) / n_all.sum(1)).mean() - exact) < 1e-9
    fm = np.mean([ap_score(y[fold == k], p[fold == k]) for k in range(C["n_folds"])])
    loo = [ap_score(y[g != i], p[g != i]) for i in range(G)]
    return dict(arm=a, method=m, t=t, auprc=exact, auprc_fold_mean=fm), boot, np.array(loo)


out = Parallel(n_jobs=8)(delayed(one)(a, m, t) for a in ARMS for m in M for t in range(3))
seed = pd.DataFrame([o[0] for o in out])
seed.to_csv(RES / "chb_auprc_exact_seed.csv", index=False)
pt = seed.groupby(["arm", "method"])[["auprc", "auprc_fold_mean"]].mean()
A = {(a, m): np.mean([o[1] for o in out if (o[0]["arm"], o[0]["method"]) == (a, m)], 0) for a in ARMS for m in M}
L = {(a, m): np.mean([o[2] for o in out if (o[0]["arm"], o[0]["method"]) == (a, m)], 0) for a in ARMS for m in M}
pd.DataFrame([dict(arm=a, method=m, **pt.loc[(a, m)], ci_lo=np.percentile(v, 2.5), ci_hi=np.percentile(v, 97.5),
                   loo_min=L[a, m].min(), loo_max=L[a, m].max()) for (a, m), v in A.items()]
             ).to_csv(RES / "chb_auprc_exact.csv", index=False)

rows = []


def family(name, arm, pairs):
    f = []
    for ka, kb in pairs:
        d = A[ka] - A[kb]
        p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / len(d))
        f.append(dict(family=name, arm=arm, a=ka[1], b=kb[1], diff=pt.auprc[ka] - pt.auprc[kb],
                      ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), p_boot=p))
    rows.extend(dict(r, p_holm=h) for r, h in zip(f, holm([r["p_boot"] for r in f])))


for a in ARMS:
    family("R2", a, [((a, r), (a, b)) for r in M[:4] for b in M[4:]])
family("R3", "chb_tuned-bonn_frozen", [(("chb_tuned", m), ("bonn_frozen", m)) for m in M])
con = pd.DataFrame(rows)
con.to_csv(RES / "chb_auprc_exact_contrasts.csv", index=False)

d1b = pd.read_csv(RES / "d1b_summary.csv")
rank = {}
for a in ARMS:
    bm = np.stack([A[a, m] for m in M], 1)
    for P in ("P2", "P3"):
        b = d1b[(d1b.arm == "lr_tuned") & (d1b.protocol == P)].set_index("method").macro_f1_mean.reindex(M).to_numpy()
        tb = [kendalltau(b, r).statistic for r in bm]
        rank[f"{a}|{P}"] = dict(tau_b=kendalltau(b, pt.auprc.loc[a].reindex(M)).statistic,
                                ci_lo=np.percentile(tb, 2.5), ci_hi=np.percentile(tb, 97.5),
                                tau_b_fold_mean=kendalltau(b, pt.auprc_fold_mean.loc[a].reindex(M)).statistic)
(RES / "chb_auprc_exact_rank.json").write_text(json.dumps(rank, indent=1, default=float))
print(pd.read_csv(RES / "chb_auprc_exact.csv").round(4).to_string())
print(con.round(4).to_string())
print(json.dumps(rank, indent=1, default=float))

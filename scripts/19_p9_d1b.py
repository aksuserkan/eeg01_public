"""Phase 9 D1b: per-run metrics, seed-averaged summary, variance components, corrected t-tests (+Holm) and paired
segment bootstrap CIs for the 6 methods x 2 arms x 2 protocols.

Outputs (docs/results): d1b_metrics.csv, d1b_summary.csv, d1b_variance.csv, stats_ttest_d1b.csv,
stats_bootstrap_d1b.csv (pairs + per-method CIs).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg01.config import docs_root, load_config  # noqa: E402
from eeg01.eval import fold_metrics  # noqa: E402
from eeg01.phase9 import (ARMS, METHODS, PAIRS, SEEDS, arm_dir, arm_lr, bootstrap_f1, load_selection,  # noqa: E402
                          nb_ratio, percentile_ci, split_folds, variance_components)
from eeg01.splits import load_split  # noqa: E402
from eeg01.stats import corrected_resampled_ttest, holm  # noqa: E402

cfg = load_config()
RES = docs_root(cfg) / "results"
sel = load_selection(cfg)
NC = {"P3": 3, "P2": 2}
COLS = ["accuracy", "macro_f1", "ictal_recall", "ictal_precision", "balanced_acc", "kappa", "roc_auc"]
SF = split_folds(cfg)

rows, oofs = [], {}
for arm in ARMS:
    for P in ("P3", "P2"):
        for m in METHODS:
            for r, k in SF:
                test_ids = load_split(cfg, P, r, k)["test"]
                for t in SEEDS:
                    d = arm_dir(cfg, sel, arm, P, m, r, k, t)
                    oof = pd.read_csv(d / "oof_pred.csv")
                    assert list(oof.seg_id) == list(test_ids), d
                    oofs[(arm, P, m, r, k, t)] = oof
                    rows.append(dict(arm=arm, protocol=P, method=m, rep=r, fold=k, t=t,
                                     lr=arm_lr(cfg, sel, arm, P, m, r, k, t), run_dir=str(d),
                                     **fold_metrics(oof.y_true.to_numpy(), oof.y_pred.to_numpy(),
                                                    oof.y_prob.to_numpy(), P)))
df = pd.DataFrame(rows)
df.to_csv(RES / "d1b_metrics.csv", index=False)

# seed-averaged per split-fold, then mean +- SD over the 15 split-folds
sa = df.groupby(["arm", "protocol", "method", "rep", "fold"])[COLS].mean().reset_index()
g = sa.groupby(["arm", "protocol", "method"])
summ = g[COLS].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ["n_splitfolds"] = g.size()
summ = summ.reset_index()
# amplitude-LR shortcut reference (Phase 4, unchanged; no seeds/arms)
amp = pd.read_csv(RES / "d1_metrics.csv").query("method == 'amplitude_lr'")
ga = amp.groupby("protocol")
asum = ga[COLS].agg(["mean", "std"]); asum.columns = [f"{a}_{b}" for a, b in asum.columns]
asum["n_splitfolds"] = ga.size(); asum = asum.reset_index().assign(arm="reference", method="amplitude_lr")
# lr choice frequencies (tuned arm)
lrf = df[df.arm == "lr_tuned"].groupby(["protocol", "method"]).lr.value_counts().unstack(fill_value=0)
lrf.columns = [f"n_lr_{c:.0e}" for c in lrf.columns]
summ = summ.merge(lrf.reset_index().assign(arm="lr_tuned"), on=["arm", "protocol", "method"], how="left")
pd.concat([summ, asum], ignore_index=True).to_csv(RES / "d1b_summary.csv", index=False)

# variance components (split-fold vs training seed)
vrows = []
for (arm, P, m), gg in df.groupby(["arm", "protocol", "method"]):
    for col in ("macro_f1", "accuracy"):
        vrows.append(dict(arm=arm, protocol=P, method=m, metric=col, **variance_components(gg, col)))
pd.DataFrame(vrows).to_csv(RES / "d1b_variance.csv", index=False)

# corrected t-tests, Holm over the 15 pairs (per arm x protocol x metric)
trows = []
for arm in ARMS:
    for P in ("P3", "P2"):
        ratio = nb_ratio(cfg, P)
        for met in ["macro_f1", "accuracy", "ictal_recall"] + (["roc_auc"] if P == "P2" else []):
            vec = {m: sa[(sa.arm == arm) & (sa.protocol == P) & (sa.method == m)].sort_values(["rep", "fold"])[met]
                   .to_numpy() for m in METHODS}
            block = [dict(arm=arm, protocol=P, metric=met, method_a=a, method_b=b, ratio=ratio,
                          **corrected_resampled_ttest(vec[a], vec[b], ratio)) for a, b in PAIRS]
            for x, ph in zip(block, holm([x["p"] for x in block])):
                x["p_holm"] = ph; x["sig_0.05"] = bool(ph < 0.05)
            trows += block
tt = pd.DataFrame(trows)
tt["primary"] = (tt.arm == "lr_tuned") & (tt.protocol == "P3") & (tt.metric == "macro_f1")
tt.to_csv(RES / "stats_ttest_d1b.csv", index=False)

# paired segment bootstrap (B = 10 000), macro-F1
brows = []
for arm in ARMS:
    for P in ("P3", "P2"):
        folds = []
        for r, k in SF:
            y = oofs[(arm, P, METHODS[0], r, k, 0)].y_true.to_numpy()
            folds.append(dict(y=y, pred={m: np.stack([oofs[(arm, P, m, r, k, t)].y_pred.to_numpy() for t in SEEDS])
                                         for m in METHODS}))
        bs = bootstrap_f1(folds, NC[P], B=10_000, seed=0)
        obs = {m: sa[(sa.arm == arm) & (sa.protocol == P) & (sa.method == m)].macro_f1.mean() for m in METHODS}
        for m in METHODS:
            lo, hi = percentile_ci(bs[m])
            brows.append(dict(kind="method", arm=arm, protocol=P, method_a=m, method_b="", estimate=obs[m],
                              ci_lo=lo, ci_hi=hi, boot_se=float(bs[m].std(ddof=1)), B=10_000))
        for a, b in PAIRS:
            lo, hi = percentile_ci(bs[a] - bs[b])
            brows.append(dict(kind="pair", arm=arm, protocol=P, method_a=a, method_b=b, estimate=obs[a] - obs[b],
                              ci_lo=lo, ci_hi=hi, boot_se=float((bs[a] - bs[b]).std(ddof=1)), B=10_000))
pd.DataFrame(brows).to_csv(RES / "stats_bootstrap_d1b.csv", index=False)

pd.set_option("display.width", 250)
s = summ[summ.arm == "lr_tuned"]
print(s[["protocol", "method", "macro_f1_mean", "macro_f1_std", "accuracy_mean", "ictal_recall_mean"]].round(4)
      .to_string(index=False))
print(tt[tt.primary][["method_a", "method_b", "mean_diff", "p", "p_holm", "sig_0.05"]].round(4).to_string(index=False))

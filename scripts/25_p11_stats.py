"""Phase 11: effect sizes (grouped bootstrap + Nadeau-Bengio side by side), TOST, calibration, error analysis,
learning curves. No training; reads the 1080 Phase 9 runs (oof_pred.csv, d3b_pred.csv, log.csv).

Pre-registration: docs/reports/preregistration_phase11.md (commit 4c72f8b).
Outputs (docs/results): stats_bootstrap_d1c.csv, stats_effects_d1c.csv, stats_tost_d1c.csv, calibration.csv,
calibration_reliability.csv, error_by_set.csv, error_missed_ictal.csv, error_overlap.csv, error_neardup.csv,
error_shift_10db.csv, learning_curves.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.phase9 import ARMS, METHODS, PAIRS, SEEDS, arm_dir, load_selection, nb_ratio, percentile_ci, split_folds  # noqa: E402,E501
from eeg01.phase11 import (METRICS_P2, METRICS_P3, brier_multiclass, cluster_index, corrected_ci,  # noqa: E402
                           corrected_tost, ece, grouped_weights, reliability_bins, run_metrics)
from eeg01.splits import assert_no_leak, load_split  # noqa: E402
from eeg01.stats import corrected_resampled_ttest, holm  # noqa: E402

B, MARGIN = 10_000, 0.02
PROTOCOLS = ("P3", "P2")
SNRS = ("clean", "30", "20", "10")
cfg = load_config()
RES = docs_root(cfg) / "results"
sel = load_selection(cfg)
SF = split_folds(cfg)
NC = {"P3": 3, "P2": 2}
MET = {"P3": METRICS_P3, "P2": METRICS_P2}
groups = pd.read_csv(data_root(cfg) / "bonn" / "qc" / "groups.csv").set_index("seg_id").group.to_dict()
SET = pd.read_csv(data_root(cfg) / "bonn" / "meta.csv").set_index("seg_id").set.to_dict()
PROBC = {P: [f"prob_{c}" for c in range(NC[P])] for P in PROTOCOLS}

# ================================================================ load + sanity
splits = {(P, r, k): load_split(cfg, P, r, k) for P in PROTOCOLS for r, k in SF}
for sp in splits.values():
    assert_no_leak(sp, groups)  # no near-duplicate group crosses train/val/test
oof, d3 = {}, {}
for arm in ARMS:
    for P in PROTOCOLS:
        for m in METHODS:
            for r, k in SF:
                test = splits[(P, r, k)]["test"]
                for t in SEEDS:
                    d = arm_dir(cfg, sel, arm, P, m, r, k, t)
                    o = pd.read_csv(d / "oof_pred.csv")
                    assert list(o.seg_id) == list(test), d
                    n = pd.read_csv(d / "d3b_pred.csv", dtype={"snr": str})
                    c = n[n.snr == "clean"].reset_index(drop=True)
                    assert list(c.seg_id) == list(o.seg_id) and (c.y_pred.to_numpy() == o.y_pred.to_numpy()).all(), d
                    assert np.allclose(c[PROBC[P]].to_numpy(), o[PROBC[P]].to_numpy()), d
                    oof[(arm, P, m, r, k, t)] = o
                    d3[(arm, P, m, r, k, t)] = n
print(f"loaded {len(oof)} runs; sanity OK")

# ================================================================ A. effect sizes, bootstrap, NB, TOST
d1b = pd.read_csv(RES / "d1b_summary.csv")
ttb = pd.read_csv(RES / "stats_ttest_d1b.csv")
brows, erows, trows = [], [], []
for ai, arm in enumerate(ARMS):
    for pi, P in enumerate(PROTOCOLS):
        rng = np.random.default_rng([11, ai, pi])
        mets = MET[P]
        boot = {(m, x): np.zeros(B) for m in METHODS for x in mets}
        obs = {(m, x): np.zeros(len(SF)) for m in METHODS for x in mets}  # seed-averaged per split-fold
        for j, (r, k) in enumerate(SF):
            test = splits[(P, r, k)]["test"]
            w = grouped_weights(rng, cluster_index(test, groups), B)
            one = np.ones((1, len(test)))
            for m in METHODS:
                for t in SEEDS:
                    o = oof[(arm, P, m, r, k, t)]
                    y, p, s = o.y_true.to_numpy(), o.y_pred.to_numpy(), o.y_prob.to_numpy()
                    bm, om = run_metrics(w, y, p, s, P), run_metrics(one, y, p, s, P)
                    for x in mets:
                        boot[(m, x)] += bm[x] / (len(SEEDS) * len(SF))
                        obs[(m, x)][j] += om[x][0] / len(SEEDS)
        ratio = nb_ratio(cfg, P)
        for x in mets:
            for m in METHODS:  # sanity: point estimates equal Phase 9 summary
                ref = d1b.query("arm == @arm and protocol == @P and method == @m")[f"{x}_mean"].iloc[0]
                assert abs(obs[(m, x)].mean() - ref) < 1e-12, (arm, P, m, x)
                lo, hi = percentile_ci(boot[(m, x)])
                brows.append(dict(kind="method", arm=arm, protocol=P, metric=x, method_a=m, method_b="",
                                  estimate=obs[(m, x)].mean(), ci_lo=lo, ci_hi=hi,
                                  boot_se=float(boot[(m, x)].std(ddof=1)), B=B, resampling="grouped"))
            block_e, block_t = [], []
            for a, b in PAIRS:
                diff_b = boot[(a, x)] - boot[(b, x)]
                d = obs[(a, x)] - obs[(b, x)]
                lo, hi = percentile_ci(diff_b)
                lo90, hi90 = percentile_ci(diff_b, alpha=0.10)
                nb = corrected_resampled_ttest(obs[(a, x)], obs[(b, x)], ratio)
                q = ttb.query("arm == @arm and protocol == @P and metric == @x and method_a == @a and method_b == @b")
                if len(q):  # sanity: NB equals Phase 9
                    assert abs(q.p.iloc[0] - nb["p"]) < 1e-12 and abs(q.mean_diff.iloc[0] - nb["mean_diff"]) < 1e-12
                nlo, nhi = corrected_ci(d, ratio)
                brows.append(dict(kind="pair", arm=arm, protocol=P, metric=x, method_a=a, method_b=b,
                                  estimate=float(d.mean()), ci_lo=lo, ci_hi=hi, boot_se=float(diff_b.std(ddof=1)),
                                  B=B, resampling="grouped"))
                block_e.append(dict(arm=arm, protocol=P, metric=x, method_a=a, method_b=b, mean_diff=float(d.mean()),
                                    boot_ci_lo=lo, boot_ci_hi=hi, nb_ci_lo=nlo, nb_ci_hi=nhi, nb_t=nb["t"],
                                    nb_p=nb["p"], ratio=ratio))
                block_t.append(dict(arm=arm, protocol=P, metric=x, method_a=a, method_b=b, mean_diff=float(d.mean()),
                                    margin=MARGIN, **corrected_tost(d, ratio, MARGIN),
                                    nb_ci90_lo=corrected_ci(d, ratio, 0.10)[0], nb_ci90_hi=corrected_ci(d, ratio, 0.10)[1],
                                    boot_ci90_lo=lo90, boot_ci90_hi=hi90))
            for e, ph in zip(block_e, holm([e["nb_p"] for e in block_e])):
                e["nb_p_holm"] = ph
                e["verdict"] = ("different" if ph < 0.05 else "not_significantly_different")
            for e, ph in zip(block_t, holm([e["p_tost"] for e in block_t])):
                e["p_tost_holm"] = ph
                e["equivalent"] = bool(ph < 0.05)
                e["boot90_inside"] = bool(e["boot_ci90_lo"] > -MARGIN and e["boot_ci90_hi"] < MARGIN)
            erows += block_e
            trows += block_t
        print(f"effects {arm} {P} done")
eff = pd.DataFrame(erows)
tost = pd.DataFrame(trows)
for df in (eff, tost):
    df["primary"] = (df.arm == "lr_tuned") & (df.protocol == "P3") & (df.metric == "macro_f1")
tost = tost.merge(eff[["arm", "protocol", "metric", "method_a", "method_b", "nb_p_holm"]],
                  on=["arm", "protocol", "metric", "method_a", "method_b"])
eff["verdict"] = np.where(eff.nb_p_holm < 0.05, "different",
                          np.where(eff.merge(tost[["arm", "protocol", "metric", "method_a", "method_b", "equivalent"]],
                                             on=["arm", "protocol", "metric", "method_a", "method_b"]).equivalent,
                                   "equivalent_within_margin", "not_significantly_different"))
pd.DataFrame(brows).to_csv(RES / "stats_bootstrap_d1c.csv", index=False)
eff.to_csv(RES / "stats_effects_d1c.csv", index=False)
tost.to_csv(RES / "stats_tost_d1c.csv", index=False)

# ================================================================ B. calibration
crows, rel = [], []
pool = {}  # (P3 lr_tuned) pooled probabilities for reliability diagrams
for arm in ARMS:
    for P in PROTOCOLS:
        for m in METHODS:
            per = {c: {"brier": np.zeros(len(SF)), "ece": np.zeros(len(SF))} for c in SNRS}
            for j, (r, k) in enumerate(SF):
                for t in SEEDS:
                    n = d3[(arm, P, m, r, k, t)]
                    y_of = dict(zip(oof[(arm, P, m, r, k, t)].seg_id, oof[(arm, P, m, r, k, t)].y_true))
                    for c in SNRS:
                        g = n[n.snr == c]
                        vals = []
                        for _, gg in g.groupby("realization"):
                            pr, yy = gg[PROBC[P]].to_numpy(), gg.seg_id.map(y_of).to_numpy()
                            vals.append((brier_multiclass(pr, yy), ece(pr, yy)))
                            if arm == "lr_tuned" and P == "P3" and c in ("clean", "20", "10"):
                                pool.setdefault((m, c), []).append((pr, yy))
                        per[c]["brier"][j] += np.mean([v[0] for v in vals]) / len(SEEDS)
                        per[c]["ece"][j] += np.mean([v[1] for v in vals]) / len(SEEDS)
            for c in SNRS:
                crows.append(dict(arm=arm, protocol=P, method=m, condition=c,
                                  brier_mean=per[c]["brier"].mean(), brier_sd=per[c]["brier"].std(ddof=1),
                                  ece_mean=per[c]["ece"].mean(), ece_sd=per[c]["ece"].std(ddof=1), n_splitfolds=len(SF)))
for (m, c), lst in pool.items():
    pr = np.concatenate([a for a, _ in lst]); yy = np.concatenate([b for _, b in lst])
    for b_ in reliability_bins(pr, yy):
        rel.append(dict(protocol="P3", arm="lr_tuned", method=m, condition=c, n_pred=len(yy), **b_))
pd.DataFrame(crows).to_csv(RES / "calibration.csv", index=False)
pd.DataFrame(rel).to_csv(RES / "calibration_reliability.csv", index=False)
print("calibration done")

# ================================================================ C. error analysis (lr_tuned)
ARM = "lr_tuned"
long = []
for P in PROTOCOLS:
    for m in METHODS:
        for r, k in SF:
            for t in SEEDS:
                n = d3[(ARM, P, m, r, k, t)]
                y_of = dict(zip(oof[(ARM, P, m, r, k, t)].seg_id, oof[(ARM, P, m, r, k, t)].y_true))
                long.append(n[["seg_id", "snr", "realization", "y_pred"]].assign(protocol=P, method=m, rep=r, fold=k, t=t,
                                                                                 y_true=n.seg_id.map(y_of)))
L = pd.concat(long, ignore_index=True)
L["set"] = L.seg_id.map(SET)
L["wrong"] = (L.y_pred != L.y_true).astype(int)
L["neardup"] = L.seg_id.map(lambda s: groups[s]).map(pd.Series(list(groups.values())).value_counts()) > 1
clean = L[L.snr == "clean"]

# C1 error by set
ebs = (L.groupby(["protocol", "method", "snr", "set"]).wrong.agg(["mean", "sum", "size"]).reset_index()
       .rename(columns={"mean": "error_rate", "sum": "n_wrong", "size": "n_pred"}))
ebs.to_csv(RES / "error_by_set.csv", index=False)

# segment error rate over the 9 clean predictions per method
seg = clean.groupby(["protocol", "method", "seg_id"]).agg(error_rate=("wrong", "mean"), n_pred=("wrong", "size"),
                                                          y_true=("y_true", "first")).reset_index()
assert (seg.n_pred == 9).all()
seg["set"] = seg.seg_id.map(SET)

# C2 missed ictal segments
ict = seg[seg.set == "S"].pivot_table(index=["protocol", "seg_id"], columns="method", values="error_rate").reset_index()
ict["n_methods_ge50"] = (ict[METHODS] >= 0.5).sum(axis=1)
ict["n_methods_any_error"] = (ict[METHODS] > 0).sum(axis=1)
ict = ict[ict.n_methods_any_error > 0].sort_values(["protocol", "n_methods_ge50", "seg_id"], ascending=[True, False, True])
ict.to_csv(RES / "error_missed_ictal.csv", index=False)

# C3 error overlap
orows = []
for P in PROTOCOLS:
    cP = clean[clean.protocol == P]
    W = {m: g.set_index(["rep", "fold", "t", "seg_id"]).wrong.sort_index() for m, g in cP.groupby("method")}
    cons = {m: set(seg[(seg.protocol == P) & (seg.method == m) & (seg.error_rate >= 0.5)].seg_id) for m in METHODS}
    for a, b in PAIRS:
        wa, wb = W[a], W[b]
        assert (wa.index == wb.index).all()
        j = pd.DataFrame({"a": wa.to_numpy(), "b": wb.to_numpy()}, index=wa.index).groupby(level=[0, 1, 2])
        inter = j.apply(lambda g: int(((g.a == 1) & (g.b == 1)).sum()))
        union = j.apply(lambda g: int(((g.a == 1) | (g.b == 1)).sum()))
        both_wrong = inter / j.size()
        jac = (inter / union.where(union > 0)).dropna()
        u = cons[a] | cons[b]
        orows.append(dict(protocol=P, method_a=a, method_b=b, jaccard_run_mean=float(jac.mean()),
                          n_runs_nonempty_union=int(len(jac)), n_runs=int(len(union)),
                          acc_a=float(1 - wa.mean()), acc_b=float(1 - wb.mean()),
                          oracle_acc=float(1 - both_wrong.mean()),
                          n_consistent_a=len(cons[a]), n_consistent_b=len(cons[b]),
                          jaccard_segment=float(len(cons[a] & cons[b]) / len(u)) if u else np.nan))
pd.DataFrame(orows).to_csv(RES / "error_overlap.csv", index=False)

# C4 near-duplicate segments vs other segments of the same classes
nrows = []
for (P, m), g in clean.groupby(["protocol", "method"]):
    dup = g[g.neardup]
    oth = g[(~g.neardup) & (g.y_true.isin(dup.y_true.unique()))]
    nrows.append(dict(protocol=P, method=m, n_dup_segments=dup.seg_id.nunique(), error_rate_dup=dup.wrong.mean(),
                      n_pred_dup=len(dup), n_other_segments=oth.seg_id.nunique(), error_rate_other=oth.wrong.mean(),
                      n_pred_other=len(oth), dup_classes=",".join(map(str, sorted(dup.y_true.unique())))))
pd.DataFrame(nrows).to_csv(RES / "error_neardup.csv", index=False)

# C5 shift of predictions by true set (P3): clean / 20 / 10 dB
s3 = L[(L.protocol == "P3") & L.snr.isin(["clean", "20", "10"])]
sh = (s3.groupby(["method", "snr", "set"]).y_pred.value_counts(normalize=True).unstack(fill_value=0.0)
      .rename(columns={0: "share_healthy", 1: "share_interictal", 2: "share_ictal"}).reset_index())
sh = sh.merge(s3.groupby(["method", "snr", "set"]).size().rename("n_pred").reset_index())
sh.to_csv(RES / "error_shift_10db.csv", index=False)
print("errors done")

# ================================================================ D. learning curves (lr_tuned)
lrows = []
for P in PROTOCOLS:
    for m in METHODS:
        logs = [pd.read_csv(arm_dir(cfg, sel, ARM, P, m, r, k, t) / "log.csv").reindex(
            columns=["epoch", "train_loss", "val_macro_f1", "val_acc", "val_loss"]) for r, k in SF for t in SEEDS]
        allc = pd.concat(logs, ignore_index=True)
        for ep, g in allc.groupby("epoch"):
            row = dict(protocol=P, method=m, epoch=int(ep), n_active=len(g), n_runs=len(logs))
            for col in ("train_loss", "val_loss", "val_macro_f1"):
                v = g[col].dropna() if col in g else pd.Series(dtype=float)  # reused Phase 4 logs lack val_loss
                q1, med, q3 = np.percentile(v, [25, 50, 75]) if len(v) else (np.nan,) * 3
                row.update({f"{col}_q1": q1, f"{col}_median": med, f"{col}_q3": q3, f"{col}_n": len(v)})
            lrows.append(row)
pd.DataFrame(lrows).to_csv(RES / "learning_curves.csv", index=False)
print("learning curves done")

pd.set_option("display.width", 250)
pe = eff[eff.primary][["method_a", "method_b", "mean_diff", "boot_ci_lo", "boot_ci_hi", "nb_ci_lo", "nb_ci_hi",
                       "nb_p_holm", "verdict"]]
print(pe.round(4).to_string(index=False))
print(tost[tost.primary][["method_a", "method_b", "mean_diff", "p_tost", "p_tost_holm", "equivalent",
                          "boot90_inside"]].round(4).to_string(index=False))

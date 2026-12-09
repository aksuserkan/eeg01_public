"""Phase 12 (D3c) statistics: per (arm x protocol x type x SNR) cell, Nadeau-Bengio corrected t-test + Holm in two
families (R: 8 representation-baseline pairs; W: 6 representation pairs + STFT vs 1D-ResNet), the 96-test Holm
sensitivity for family R, grouped paired bootstrap 95 % CIs, and the pre-registered noise-axis decision rule.
Pre-registration: docs/reports/preregistration_phase12.md (§6-7).

Inputs: docs/results/d3c_noise.csv, runs/.../d3c_pred.csv. Outputs: docs/results/stats_ttest_d3c.csv,
stats_bootstrap_d3c.csv, d3c_decision.json.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg02.config import data_root, docs_root, load_config  # noqa: E402
from eeg02.noise import SNRS_DB, TYPES  # noqa: E402
from eeg02.phase9 import ARMS, BASES, METHODS, REPS_M, SEEDS, arm_dir, load_selection, nb_ratio, percentile_ci, split_folds  # noqa: E402,E501
from eeg02.phase11 import cluster_index, corrected_ci, grouped_weights, run_metrics  # noqa: E402
from eeg02.splits import assert_no_leak, load_split  # noqa: E402
from eeg02.stats import corrected_resampled_ttest, holm  # noqa: E402
from eeg02.train import git_info  # noqa: E402

B = 10_000
METRICS = ("macro_f1", "ictal_recall")
PROTOCOLS = ("P3", "P2")
SNRS = [str(s) for s in SNRS_DB]
FAM_R = [(a, b) for a in REPS_M for b in BASES]
FAM_W = list(combinations(REPS_M, 2)) + [tuple(BASES)]
cfg = load_config()
RES = docs_root(cfg) / "results"
sel = load_selection(cfg)
SF = split_folds(cfg)
groups = pd.read_csv(data_root(cfg) / "bonn" / "qc" / "groups.csv").set_index("seg_id").group.to_dict()
dm = pd.read_csv(RES / "d3c_noise.csv", dtype={"snr": str})

# ================================================================ Nadeau-Bengio + Holm
rows = []
for arm in ARMS:
    for P in PROTOCOLS:
        ratio = nb_ratio(cfg, P)
        for kind in TYPES:
            for snr in SNRS:
                c = dm[(dm.arm == arm) & (dm.protocol == P) & (dm.type == kind) & (dm.snr == snr)]
                for x in METRICS:
                    v = c.pivot_table(index=["rep", "fold"], columns="method", values=x)
                    assert v.shape == (15, len(METHODS)), v.shape
                    for fam, pairs in (("R", FAM_R), ("W", FAM_W)):
                        part = []
                        for a, b in pairs:
                            tt = corrected_resampled_ttest(v[a].to_numpy(), v[b].to_numpy(), ratio)
                            lo, hi = corrected_ci(v[a].to_numpy() - v[b].to_numpy(), ratio)
                            part.append(dict(arm=arm, protocol=P, type=kind, snr=snr, metric=x, family=fam, a=a, b=b,
                                             mean_a=v[a].mean(), mean_b=v[b].mean(), nb_ci_lo=lo, nb_ci_hi=hi, **tt))
                        ph = holm([p["p"] for p in part])
                        for p, h in zip(part, ph):
                            p["p_holm"] = h
                        rows += part
tt = pd.DataFrame(rows)
tt["p_holm_all96"] = np.nan
for (arm, P, x), g in tt[tt.family == "R"].groupby(["arm", "protocol", "metric"]):
    assert len(g) == 96
    tt.loc[g.index, "p_holm_all96"] = holm(g.p.to_numpy())
tt.to_csv(RES / "stats_ttest_d3c.csv", index=False)
print(f"NB tests: {len(tt)} rows")

# ================================================================ grouped paired bootstrap
splits = {(P, r, k): load_split(cfg, P, r, k) for P in PROTOCOLS for r, k in SF}
for sp in splits.values():
    assert_no_leak(sp, groups)
preds = {}
for d in sorted({str(arm_dir(cfg, sel, arm, P, m, r, k, t)) for arm in ARMS for P in PROTOCOLS for m in METHODS
                 for r, k in SF for t in SEEDS}):
    pr = pd.read_csv(Path(d) / "d3c_pred.csv", dtype={"snr": str})
    y = pd.read_csv(Path(d) / "oof_pred.csv").set_index("seg_id")["y_true"]
    preds[d] = {(kind, snr, s): (g.y_pred.to_numpy(), g.y_prob.to_numpy())
                for (kind, snr, s), g in pr[pr.type != "clean"].groupby(["type", "snr", "realization"])}
    preds[d]["y"] = y.loc[pr.seg_id[pr.type == "clean"]].to_numpy()
print(f"loaded {len(preds)} prediction files")

brows = []
for ai, arm in enumerate(ARMS):
    for pi, P in enumerate(PROTOCOLS):
        for ti, kind in enumerate(TYPES):
            for si, snr in enumerate(SNRS):
                rng = np.random.default_rng([12, ai, pi, ti, si])
                boot = {(m, x): np.zeros(B) for m in METHODS for x in METRICS}
                for r, k in SF:
                    test = splits[(P, r, k)]["test"]
                    w = grouped_weights(rng, cluster_index(test, groups), B)
                    for m in METHODS:
                        for t in SEEDS:
                            pd_ = preds[str(arm_dir(cfg, sel, arm, P, m, r, k, t))]
                            for s in range(5):
                                yp, prob = pd_[(kind, snr, s)]
                                bm = run_metrics(w, pd_["y"], yp, prob, P)
                                for x in METRICS:
                                    boot[(m, x)] += bm[x] / (5 * len(SEEDS) * len(SF))
                c = dm[(dm.arm == arm) & (dm.protocol == P) & (dm.type == kind) & (dm.snr == snr)]
                for x in METRICS:
                    mean = c.groupby("method")[x].mean()
                    for m in METHODS:
                        lo, hi = percentile_ci(boot[(m, x)])
                        brows.append(dict(arm=arm, protocol=P, type=kind, snr=snr, metric=x, kind="method", a=m, b="",
                                          est=mean[m], ci_lo=lo, ci_hi=hi))
                    for fam, pairs in (("R", FAM_R), ("W", FAM_W)):
                        for a, b in pairs:
                            lo, hi = percentile_ci(boot[(a, x)] - boot[(b, x)])
                            brows.append(dict(arm=arm, protocol=P, type=kind, snr=snr, metric=x, kind=f"pair_{fam}",
                                              a=a, b=b, est=mean[a] - mean[b], ci_lo=lo, ci_hi=hi))
        print(f"bootstrap done: {arm} {P}")
bs = pd.DataFrame(brows)
bs.to_csv(RES / "stats_bootstrap_d3c.csv", index=False)

# ================================================================ decision rule (primary: P3, lr_tuned, macro-F1)
prim = tt[(tt.arm == "lr_tuned") & (tt.protocol == "P3") & (tt.metric == "macro_f1") & (tt.family == "R")]
dec = {}
for kind in TYPES:
    hits, detail = [], []
    for rep in REPS_M:
        for snr in ("20", "10"):
            g = prim[(prim.type == kind) & (prim.snr == snr) & (prim.a == rep)].set_index("b")
            ok = bool(((g.p_holm < 0.05) & (g.mean_diff > 0)).all())
            ok96 = bool(((g.p_holm_all96 < 0.05) & (g.mean_diff > 0)).all())
            detail.append(dict(rep=rep, snr=snr, f1_rep=float(g.mean_a.iloc[0]),
                               **{f"diff_vs_{b}": float(g.loc[b, "mean_diff"]) for b in BASES},
                               **{f"p_holm_vs_{b}": float(g.loc[b, "p_holm"]) for b in BASES},
                               **{f"p_holm96_vs_{b}": float(g.loc[b, "p_holm_all96"]) for b in BASES},
                               meets_rule=ok, meets_rule_96=ok96))
            if ok:
                hits.append(dict(rep=rep, snr=snr, survives_96=ok96))
    dec[kind] = dict(noise_advantage=hits, tests=detail)
out = dict(primary=dict(protocol="P3", arm="lr_tuned", metric="macro_f1", family="R"),
           rule="representation beats both baselines (Holm p<0.05 within family R of the cell, positive mean diff) "
                "at 20 or 10 dB", label="pre-registered, hypothesis-generating (see preregistration Disclosure)",
           by_type=dec, any_advantage=any(v["noise_advantage"] for v in dec.values()),
           preregistration="docs/reports/preregistration_phase12.md", git=git_info(cfg))
(RES / "d3c_decision.json").write_text(json.dumps(out, indent=1))
for kind in TYPES:
    print(kind, dec[kind]["noise_advantage"] or "none")

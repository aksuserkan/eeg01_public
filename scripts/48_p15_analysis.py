"""Phase 15 analysis (pre-registration §7-8): window, balanced and event metrics; patient-group bootstrap; R1 rank
preservation, R2 representations vs baselines, R3 tuned vs frozen; heterogeneity; selection stability; mains share.

Bootstrap: B = 2000 resamples of the 23 patient groups (seed 42), shared by all arms / methods / seeds. Threshold
metrics from per-group confusion counts; AUROC / AUPRC from per-group score histograms on 4096 quantile bins of each
model's pooled scores (point estimates are exact, from sklearn). Metrics are computed per seed t and averaged.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from eeg02 import chb  # noqa: E402
from eeg02 import chb_train as ct  # noqa: E402
from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.phase9 import LABEL  # noqa: E402
from eeg02.stats import holm  # noqa: E402

cfg = load_config()
C = cfg["chbmit"]
RES, FIG = docs_root(cfg) / "results", docs_root(cfg) / "figures"
M, REPS, BASES = chb.METHODS, chb.METHODS[:4], chb.METHODS[4:]
ARMS, TS, K = chb.ARMS, (0, 1, 2), C["n_folds"]
B, NB = C["n_boot"], 4096
COL = dict(zip(M, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
MRK = dict(zip(M, ["o", "s", "^", "D", "P", "X"]))
INK, INK2 = "#222222", "#666666"
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ data
sel_f = RES / "chb_selected.json"
sha = hashlib.sha256(sel_f.read_bytes()).hexdigest()
assert sel_f.with_suffix(".sha256").read_text().strip() == sha
SEL = {(c["method"], c["fold"]): c["selected"] for c in json.loads(sel_f.read_text())["cells"]}
win = ct.windows(cfg)
records = pd.read_csv(chb.chb_root(cfg) / "records.csv").set_index("record")
seiz = pd.read_csv(chb.chb_root(cfg) / "seizures.csv", keep_default_na=False)
GROUPS = sorted(win.patient_group_id.unique())
gix = {g: i for i, g in enumerate(GROUPS)}
G = len(GROUPS)


def cid_of(arm, m, k):
    return "c0" if arm == "bonn_frozen" else SEL[(m, k)]


def preds(arm, m, t) -> pd.DataFrame:
    parts = []
    for k in range(K):
        d = ct.run_dir(cfg, m, cid_of(arm, m, k), k, t)
        z = np.load(d / "test_pred.npz")
        js = json.loads((d / "test_pred.json").read_text())
        assert js["selection_sha256"] == sha
        assert np.array_equal(z["win"], ct.fold_indices(cfg, k)["test"])
        parts.append(pd.DataFrame(dict(win=z["win"], p=z["p_ictal"])))
    p = pd.concat(parts).set_index("win").sort_index()
    assert p.index.is_unique and len(p) == int((win.label != chb.FLAT).sum())   # every window predicted exactly once
    return p


PRED = {(a, m, t): preds(a, m, t) for a in ARMS for m in M for t in TS}
task = win[win.task_label >= 0]
ytask = task.task_label.to_numpy()
gtask = task.patient_group_id.map(gix).to_numpy()
print(f"loaded {len(PRED)} prediction sets; task windows {len(task)} (ictal {ytask.sum()})")


# ------------------------------------------------------------------------------------------ metrics
def thr_metrics(tp, fn, tn, fp):
    sens = tp / np.maximum(tp + fn, 1e-12)
    spec = tn / np.maximum(tn + fp, 1e-12)
    f1p = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    f1n = 2 * tn / np.maximum(2 * tn + fn + fp, 1e-12)
    return dict(sensitivity=sens, specificity=spec, balanced_acc=(sens + spec) / 2, macro_f1=(f1p + f1n) / 2)


def hist_auc(pos, neg):
    """pos, neg: [..., NB] counts in ascending score bins -> (AUROC, AP)."""
    P, N = pos.sum(-1), neg.sum(-1)
    nbelow = np.cumsum(neg, -1) - neg
    auroc = (pos * (nbelow + 0.5 * neg)).sum(-1) / np.maximum(P * N, 1e-12)
    tp = np.cumsum(pos[..., ::-1], -1)
    fp = np.cumsum(neg[..., ::-1], -1)
    prec = tp / np.maximum(tp + fp, 1e-12)
    ap = (pos[..., ::-1] * prec).sum(-1) / np.maximum(P, 1e-12)
    return auroc, ap


rng = np.random.default_rng(C["boot_seed"])
WB = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)]).astype(float)   # B x G

point_rows, boot = [], {}           # boot[(arm, m)] = dict(metric -> B array, mean over t)
grp_rows = []
for a in ARMS:
    for m in M:
        accb = {}
        for t in TS:
            p = PRED[(a, m, t)].loc[task.win].p.to_numpy()
            yhat = (p > 0.5).astype(int)
            cnt = np.zeros((G, 4))
            for j, (yy, hh) in enumerate([(1, 1), (1, 0), (0, 0), (0, 1)]):       # tp fn tn fp
                cnt[:, j] = np.bincount(gtask[(ytask == yy) & (yhat == hh)], minlength=G)
            pt = {k: float(v) for k, v in thr_metrics(*cnt.sum(0)).items()}
            pt.update(auroc=roc_auc_score(ytask, p), auprc=average_precision_score(ytask, p))
            point_rows.append(dict(arm=a, method=m, t=t, **pt))
            edges = np.quantile(p, np.linspace(0, 1, NB + 1)[1:-1])
            b = np.searchsorted(edges, p, side="right")
            hp = np.zeros((G, NB)); hn = np.zeros((G, NB))
            np.add.at(hp, (gtask[ytask == 1], b[ytask == 1]), 1)
            np.add.at(hn, (gtask[ytask == 0], b[ytask == 0]), 1)
            bt = thr_metrics(*(WB @ cnt).T)
            bt["auroc"], bt["auprc"] = hist_auc(WB @ hp, WB @ hn)
            for k_, v in bt.items():
                accb[k_] = accb.get(k_, 0) + v / len(TS)
            for g in range(G):                                                  # per-group (heterogeneity)
                sel = gtask == g
                yy, pp = ytask[sel], p[sel]
                grp_rows.append(dict(arm=a, method=m, t=t, patient_group_id=GROUPS[g], n_ictal=int(yy.sum()),
                                     n_windows=int(sel.sum()),
                                     recall=float(yhat[sel][yy == 1].mean()) if yy.sum() else np.nan,
                                     specificity=float(1 - yhat[sel][yy == 0].mean()),
                                     auroc=roc_auc_score(yy, pp) if 0 < yy.sum() < len(yy) else np.nan))
        boot[(a, m)] = accb
        print(f"  window metrics {a} {m}")
seed_df = pd.DataFrame(point_rows)
seed_df.to_csv(RES / "chb_metrics_seed.csv", index=False)
MET = ["auprc", "auroc", "macro_f1", "sensitivity", "specificity", "balanced_acc"]
rows = []
for (a, m), bb in boot.items():
    s = seed_df[(seed_df.arm == a) & (seed_df.method == m)]
    for k_ in MET:
        rows.append(dict(arm=a, method=m, metric=k_, mean=s[k_].mean(), sd_seed=s[k_].std(ddof=1),
                         ci_lo=np.percentile(bb[k_], 2.5), ci_hi=np.percentile(bb[k_], 97.5)))
summ = pd.DataFrame(rows)
summ.to_csv(RES / "chb_metrics.csv", index=False)
prev = ytask.mean()

# ------------------------------------------------------------------------------------------ balanced scenario
bal_rows = []
bal_idx = np.concatenate([chb.balanced_test(task[task.fold == k].set_index("win", drop=False), C["boot_seed"])
                          for k in range(K)])
yb = win.loc[bal_idx, "task_label"].to_numpy()
for a in ARMS:
    for m in M:
        vals = []
        for t in TS:
            p = PRED[(a, m, t)].loc[bal_idx].p.to_numpy()
            yh = (p > 0.5).astype(int)
            tp, fn = ((yb == 1) & (yh == 1)).sum(), ((yb == 1) & (yh == 0)).sum()
            tn, fp = ((yb == 0) & (yh == 0)).sum(), ((yb == 0) & (yh == 1)).sum()
            vals.append(dict(**{k_: float(v) for k_, v in thr_metrics(tp, fn, tn, fp).items()},
                             auroc=roc_auc_score(yb, p)))
        v = pd.DataFrame(vals)
        bal_rows.append(dict(arm=a, method=m, n=len(bal_idx), **{f"{c}_mean": v[c].mean() for c in v},
                             **{f"{c}_sd": v[c].std(ddof=1) for c in v}))
pd.DataFrame(bal_rows).to_csv(RES / "chb_balanced.csv", index=False)

# ------------------------------------------------------------------------------------------ events
allw = win[win.label != chb.FLAT]
ev_rows, ev_sz_rows, evb = [], [], {}
short = set(seiz.seizure_uid[seiz.duration_s < C["short_seizure_s"]])
has_win = set(win.seizure_uid[win.label == chb.ICTAL])
for a in ARMS:
    for m in M:
        acc = dict(sens=0, sens_short=0, fa_h=0)
        for t in TS:
            p = PRED[(a, m, t)].loc[allw.win].p.to_numpy()
            pr = pd.DataFrame(dict(record=allw.record.to_numpy(), start_s=allw.start_s.to_numpy(),
                                   end_s=allw.end_s.to_numpy(), y_pred=(p > 0.5).astype(int)))
            s, r = chb.score_events(pr, seiz, records, C["cooldown_s"])
            assert len(s) == len(seiz), "every seizure must be scored"
            s["patient_group_id"] = s.record.map(records.patient_group_id)
            s["short"] = s.seizure_uid.isin(short)
            s["has_ictal_window"] = s.seizure_uid.isin(has_win)
            ev_sz_rows.append(s.assign(arm=a, method=m, t=t))
            ev_rows.append(dict(arm=a, method=m, t=t, n_seizures=len(s), event_sensitivity=s.detected.mean(),
                                sens_short=s[s.short].detected.mean(), sens_long=s[~s.short].detected.mean(),
                                sens_with_window=s[s.has_ictal_window].detected.mean(),
                                sens_without_window=s[~s.has_ictal_window].detected.mean(),
                                false_alarms=int(r.false_alarms.sum()), hours=r.hours.sum(),
                                fa_per_hour=r.false_alarms.sum() / r.hours.sum()))
            det = np.bincount(s.patient_group_id.map(gix), weights=s.detected, minlength=G)
            nsz = np.bincount(s.patient_group_id.map(gix), minlength=G)
            dsh = np.bincount(s[s.short].patient_group_id.map(gix), weights=s[s.short].detected, minlength=G)
            nsh = np.bincount(s[s.short].patient_group_id.map(gix), minlength=G)
            fa = np.bincount(r.patient_group_id.map(gix), weights=r.false_alarms, minlength=G)
            hrs = np.bincount(r.patient_group_id.map(gix), weights=r.hours, minlength=G)
            acc["sens"] = acc["sens"] + (WB @ det) / (WB @ nsz) / 3
            acc["sens_short"] = acc["sens_short"] + (WB @ dsh) / np.maximum(WB @ nsh, 1e-12) / 3
            acc["fa_h"] = acc["fa_h"] + (WB @ fa) / (WB @ hrs) / 3
        evb[(a, m)] = acc
ev = pd.DataFrame(ev_rows)
ev.to_csv(RES / "chb_events_seed.csv", index=False)
pd.concat(ev_sz_rows).to_csv(RES / "chb_events_seizures.csv.gz", index=False)
ev_sum = ev.groupby(["arm", "method"]).mean(numeric_only=True).drop(columns="t").reset_index()
for c_, k_ in (("event_sensitivity", "sens"), ("sens_short", "sens_short"), ("fa_per_hour", "fa_h")):
    ev_sum[f"{c_}_ci_lo"] = [np.nanpercentile(evb[(a, m)][k_], 2.5) for a, m in zip(ev_sum.arm, ev_sum.method)]
    ev_sum[f"{c_}_ci_hi"] = [np.nanpercentile(evb[(a, m)][k_], 97.5) for a, m in zip(ev_sum.arm, ev_sum.method)]
ev_sum.to_csv(RES / "chb_events.csv", index=False)

# ------------------------------------------------------------------------------------------ R1 rank preservation
d1b = pd.read_csv(RES / "d1b_summary.csv")
bonn = {P: d1b[(d1b.arm == "lr_tuned") & (d1b.protocol == P)].set_index("method").macro_f1_mean.reindex(M)
        for P in ("P2", "P3")}
r1 = {}
for a in ARMS:
    chb_auprc = summ[(summ.arm == a) & (summ.metric == "auprc")].set_index("method")["mean"].reindex(M)
    bmat = np.stack([boot[(a, m)]["auprc"] for m in M], 1)                         # B x 6
    for P in ("P2", "P3"):
        tau = kendalltau(bonn[P].to_numpy(), chb_auprc.to_numpy()).statistic
        tb = np.array([kendalltau(bonn[P].to_numpy(), row).statistic for row in bmat])
        lo, hi = np.percentile(tb, [2.5, 97.5])
        verdict = "preserved" if (tau >= 0.6 and lo > 0) else ("partially preserved" if lo > 0 else "not preserved")
        r1[f"{a}|{P}"] = dict(arm=a, bonn_reference=f"Phase 9 lr_tuned {P} macro-F1", tau_b=float(tau),
                              ci_lo=float(lo), ci_hi=float(hi), verdict=verdict,
                              bonn_order=list(bonn[P].sort_values(ascending=False).index),
                              chb_order=list(chb_auprc.sort_values(ascending=False).index),
                              primary=(a == "bonn_frozen" and P == "P2"))
(RES / "chb_rank.json").write_text(json.dumps(r1, indent=1))


# ------------------------------------------------------------------------------------------ R2 / R3 contrasts
def contrast(ba, bb_, pa, pb):
    d = ba - bb_
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return dict(diff=pa - pb, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), p_boot=max(p, 1 / B))


pt_mean = seed_df.groupby(["arm", "method"])[MET].mean()
crow = []
for metric in ("auprc", "balanced_acc", "macro_f1"):
    for a in ARMS:
        fam = []
        for r_ in REPS:
            for b_ in BASES:
                fam.append(dict(family="R2", arm=a, metric=metric, a=r_, b=b_,
                                **contrast(boot[(a, r_)][metric], boot[(a, b_)][metric],
                                           pt_mean.loc[(a, r_), metric], pt_mean.loc[(a, b_), metric])))
        ph = holm([f["p_boot"] for f in fam])
        crow += [dict(f, p_holm=h) for f, h in zip(fam, ph)]
    fam = [dict(family="R3", arm="chb_tuned-bonn_frozen", metric=metric, a=m, b=m,
                **contrast(boot[("chb_tuned", m)][metric], boot[("bonn_frozen", m)][metric],
                           pt_mean.loc[("chb_tuned", m), metric], pt_mean.loc[("bonn_frozen", m), metric])) for m in M]
    ph = holm([f["p_boot"] for f in fam])
    crow += [dict(f, p_holm=h) for f, h in zip(fam, ph)]
cdf = pd.DataFrame(crow)
cdf.to_csv(RES / "chb_contrasts.csv", index=False)

# ------------------------------------------------------------------------------------------ heterogeneity
gdf = pd.DataFrame(grp_rows)
gdf.to_csv(RES / "chb_group_metrics_seed.csv", index=False)
gm = gdf.groupby(["arm", "method", "patient_group_id"]).mean(numeric_only=True).drop(columns="t").reset_index()
gm.to_csv(RES / "chb_group_metrics.csv", index=False)
het = []
for (a, m), d in gm.groupby(["arm", "method"]):
    dd = d[d.n_ictal >= 10]
    ba = summ[(summ.arm == a) & (summ.method == m) & (summ.metric == "balanced_acc")].iloc[0]
    span = dd.recall.max() - dd.recall.min()
    het.append(dict(arm=a, method=m, n_groups_ge10=len(dd), recall_min=dd.recall.min(), recall_max=dd.recall.max(),
                    recall_span=span, recall_median=dd.recall.median(), ba_ci_lo=ba.ci_lo, ba_ci_hi=ba.ci_hi,
                    flag_ba_ci_contains_05=bool(ba.ci_lo <= 0.5 <= ba.ci_hi), flag_recall_span=bool(span > 0.5)))
pd.DataFrame(het).to_csv(RES / "chb_heterogeneity.csv", index=False)

# ------------------------------------------------------------------------------------------ selection stability
st = []
for m in M:
    s_ = [SEL[(m, k)] for k in range(K)]
    vc = pd.Series(s_).value_counts()
    st.append(dict(method=m, selected=" ".join(s_), modal=vc.index[0], modal_share=vc.iloc[0] / K,
                   labels="; ".join(f"{c}={p13.LABELS[m][p13.CIDS.index(c)]}" for c in sorted(set(s_)))))
pd.DataFrame(st).to_csv(RES / "chb_selection_stability.csv", index=False)

# ------------------------------------------------------------------------------------------ mains (descriptive)
pre = ct.signals(cfg, "pre")
mr, rngm = [], np.random.default_rng(0)
f = np.fft.rfftfreq(cfg["chbmit"]["window"], 1 / chb.fs_out(cfg))
band, mains = (f >= 0.5) & (f <= 85), (f >= 58) & (f <= 62)
for g in GROUPS:
    ix = np.sort(rngm.choice(task.win[task.patient_group_id == g].to_numpy(), 200, replace=False))
    P_ = np.abs(np.fft.rfft(np.asarray(pre[ix], dtype=np.float64), axis=1)) ** 2
    share = P_[:, mains].sum(1) / P_[:, band].sum(1)
    mr.append(dict(patient_group_id=g, mains_share_median=np.median(share), mains_share_p90=np.percentile(share, 90)))
pd.DataFrame(mr).to_csv(RES / "chb_mains_share.csv", index=False)

# ------------------------------------------------------------------------------------------ figures
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
for ax, metric, ttl in zip(axs, ["auprc", "balanced_acc", "auroc"], ["AUPRC (primary)", "Balanced accuracy", "AUROC"]):
    for i, m in enumerate(M):
        for j, a in enumerate(ARMS):
            r_ = summ[(summ.arm == a) & (summ.method == m) & (summ.metric == metric)].iloc[0]
            y = i + (-0.15 if j == 0 else 0.15)
            ax.plot([r_.ci_lo, r_.ci_hi], [y, y], color=COL[m], lw=1.2, alpha=1 if j == 0 else 0.5)
            ax.plot(r_["mean"], y, MRK[m], color=COL[m] if j == 0 else "white", mec=COL[m], ms=4)
    if metric == "auprc":
        ax.axvline(prev, color=INK2, lw=0.7, ls=":")
        ax.text(prev, -0.42, f" prevalence {prev:.4f}", fontsize=5.5, color=INK2, va="bottom")
    if metric in ("balanced_acc", "auroc"):
        ax.axvline(0.5, color=INK2, lw=0.7, ls=":")
    ax.set_yticks(range(len(M)), [LABEL[m] for m in M] if metric == "auprc" else [""] * len(M))
    ax.invert_yaxis()
    ax.set_title(ttl, fontsize=7.5)
axs[0].plot([], [], "o", color=INK2, ms=4, label="bonn_frozen")
axs[0].plot([], [], "o", color="white", mec=INK2, ms=4, label="chb_tuned")
axs[0].legend(fontsize=5.5, loc="lower right", frameon=False)
save(fig, "chb_window_metrics")

fig, ax = plt.subplots(figsize=(3.4, 2.6))
rk_b = bonn["P2"].rank(ascending=False)
rk_c = summ[(summ.arm == "bonn_frozen") & (summ.metric == "auprc")].set_index("method")["mean"].reindex(M) \
    .rank(ascending=False)
for m in M:
    ax.plot([0, 1], [rk_b[m], rk_c[m]], "-", color=COL[m], lw=1.4, marker=MRK[m], ms=4)
    ax.text(-0.04, rk_b[m], LABEL[m], ha="right", va="center", fontsize=6)
    ax.text(1.04, rk_c[m], LABEL[m], ha="left", va="center", fontsize=6)
ax.set_xticks([0, 1], ["Bonn P2\n(macro-F1)", "CHB-MIT\n(AUPRC, bonn_frozen)"])
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(6.5, 0.5)
ax.set_yticks(range(1, 7))
ax.set_ylabel("rank")
ax.grid(False)
rr = r1["bonn_frozen|P2"]
ax.set_title(f"Kendall τb = {rr['tau_b']:.2f} [{rr['ci_lo']:.2f}, {rr['ci_hi']:.2f}]", fontsize=7)
save(fig, "chb_rank")

fig, ax = plt.subplots(figsize=(7.2, 2.6))
gf = gm[(gm.arm == "bonn_frozen") & (gm.n_ictal > 0)]
order = gf.groupby("patient_group_id").n_ictal.first().sort_values(ascending=False).index
for i, m in enumerate(M):
    d = gf[gf.method == m].set_index("patient_group_id").reindex(order)
    ax.plot(np.arange(len(order)) + (i - 2.5) * 0.11, d.recall, MRK[m], color=COL[m], ms=3, label=LABEL[m], ls="none")
ax.set_xticks(range(len(order)), [f"{g}\n({int(n)})" for g, n in
                                  gf.groupby("patient_group_id").n_ictal.first().reindex(order).items()], fontsize=5.5)
ax.set_ylabel("ictal recall (window)")
ax.set_xlabel("patient group (ictal windows)")
ax.legend(fontsize=5.5, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
save(fig, "chb_group_recall")

fig, ax = plt.subplots(figsize=(3.4, 2.6))
for _, r_ in ev_sum.iterrows():
    filled = r_.arm == "bonn_frozen"
    ax.plot(r_.fa_per_hour, r_.event_sensitivity, MRK[r_.method], color=COL[r_.method] if filled else "white",
            mec=COL[r_.method], ms=5)
for m in M:
    ax.plot([], [], MRK[m], color=COL[m], label=LABEL[m], ls="none")
ax.set_xlabel("false alarms per hour")
ax.set_ylabel("event sensitivity")
ax.set_title("filled: bonn_frozen · open: chb_tuned", fontsize=6.5)
ax.legend(fontsize=5.5, frameon=False)
save(fig, "chb_events")

print(summ[summ.metric.isin(["auprc", "balanced_acc"])].round(4).to_string())
print(json.dumps({k: (v["tau_b"], v["ci_lo"], v["ci_hi"], v["verdict"]) for k, v in r1.items()}, indent=1))
print(ev_sum[["arm", "method", "event_sensitivity", "sens_short", "fa_per_hour"]].round(3).to_string())

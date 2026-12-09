"""Phase 13 results: ablation tables, retraining noise floor, selection stability, `tuned` vs frozen (D1), figures.

Inputs: ablation_trials.csv, ablation_selected.json (sha256 checked), lr_selection.json (Phase 9; noise floor),
d1b_metrics.csv (Phase 9 `fixed` arm = frozen reference), oof_pred.csv of Phase 13 runs.
Outputs (docs/results): ablation_tables.csv, ablation_noise_floor.json, ablation_stability.csv,
d1_tuned_metrics.csv, d1_tuned_summary.csv, stats_ttest_d1_tuned.csv; figures docs/figures/ablation_*.{png,pdf}.
"""
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg02 import phase13 as p13  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.eval import fold_metrics  # noqa: E402
from eeg02.phase9 import LABEL, nb_ratio, split_folds  # noqa: E402
from eeg02.splits import load_split  # noqa: E402
from eeg02.stats import corrected_resampled_ttest, holm  # noqa: E402
from eeg02.train import run_dir  # noqa: E402

cfg = load_config()
DOCS = docs_root(cfg)
RES, FIG = DOCS / "results", DOCS / "figures"
LR = cfg["train"]["lr"]
M = p13.METHODS
REPS_M, BASES = M[:4], M[4:]
COLS = ["accuracy", "macro_f1", "ictal_recall", "ictal_precision", "balanced_acc", "kappa", "roc_auc"]
SF = split_folds(cfg)
NF = len(SF)

f = RES / "ablation_selected.json"
assert hashlib.sha256(f.read_bytes()).hexdigest() == (RES / "ablation_selected.sha256").read_text().split()[0]
sel = json.loads(f.read_text())
SEL = {(c["protocol"], c["method"], c["rep"], c["fold"]): c["selected"] for c in sel["cells"]}
trials = pd.read_csv(RES / "ablation_trials.csv")

# ------------------------------------------------------------------ retraining noise floor (Phase 9, lr = 1e-4)
lrs = json.loads((RES / "lr_selection.json").read_text())
fl = {}
for P in ("P3", "P2"):
    v, pairs = [], []
    for c in lrs["cells"]:
        if c["protocol"] != P:
            continue
    by = {}
    for c in lrs["cells"]:
        if c["protocol"] == P:
            for cand in c["candidates"]:
                if np.isclose(cand["lr"], LR):
                    by.setdefault((c["method"], c["rep"], c["fold"]), []).append(cand["val_macro_f1"])
    assert all(len(x) == 3 for x in by.values()) and len(by) == 6 * NF
    var = [np.var(x, ddof=1) for x in by.values()]
    absd = [abs(a - b) for x in by.values() for a, b in combinations(x, 2)]
    sd = float(np.sqrt(np.mean(var)))
    fl[P] = dict(sigma_seed=sd, delta_mean15=1.96 * sd * np.sqrt(2 / NF), delta_single=1.96 * sd * np.sqrt(2),
                 median_abs_pair_diff=float(np.median(absd)), p95_abs_pair_diff=float(np.percentile(absd, 95)),
                 n_cells=len(by))
(RES / "ablation_noise_floor.json").write_text(json.dumps(dict(
    source="Phase 9 runs, lr=1e-4, t in {0,1,2}: best internal-val macro-F1; cells = 6 methods x 15 split-folds",
    rule="15-fold mean difference indistinguishable if |d| < delta_mean15 = 1.96 sigma sqrt(2/15); "
         "single fold if |d| < delta_single = 1.96 sigma sqrt(2)", **fl), indent=1))


# ------------------------------------------------------------------ test metrics (after selection)
def metrics(P, name, r, k, t):
    d = run_dir(cfg, P, name, r, k, LR, t)
    oof = pd.read_csv(d / "oof_pred.csv")
    assert list(oof.seg_id) == list(load_split(cfg, P, r, k)["test"]), d
    tp = json.loads((d / "test_pred.json").read_text()) if (d / "test_pred.json").exists() else {}
    return fold_metrics(oof.y_true.to_numpy(), oof.y_pred.to_numpy(), oof.y_prob.to_numpy(), P), tp


tmet = []   # every candidate, t = 0 (descriptive)
for P in ("P3", "P2"):
    for m in M:
        for cid in p13.CIDS:
            for r, k in SF:
                mt, tp = metrics(P, p13.run_name(m, cid), r, k, 0)
                if cid != "c0":
                    assert tp.get("lr_selection_sha256") == hashlib.sha256(f.read_bytes()).hexdigest()
                tmet.append(dict(protocol=P, method=m, cid=cid, rep=r, fold=k, test_macro_f1=mt["macro_f1"]))
tmet = pd.DataFrame(tmet)

# ------------------------------------------------------------------ ablation table
rows = []
for (P, m, cid), g in trials.groupby(["protocol", "method", "cid"], sort=False):
    g = g.sort_values(["rep", "fold"])
    g0 = trials[(trials.protocol == P) & (trials.method == m) & (trials.cid == "c0")].sort_values(["rep", "fold"])
    tt = tmet[(tmet.protocol == P) & (tmet.method == m) & (tmet.cid == cid)].sort_values(["rep", "fold"])
    t0 = tmet[(tmet.protocol == P) & (tmet.method == m) & (tmet.cid == "c0")].sort_values(["rep", "fold"])
    dv = g.val_macro_f1.to_numpy() - g0.val_macro_f1.to_numpy()
    rows.append(dict(protocol=P, method=m, cid=cid, label=g.label.iloc[0], factor=g.factor.iloc[0],
                     val_f1_mean=g.val_macro_f1.mean(), val_f1_sd=g.val_macro_f1.std(),
                     val_f1_eq1_share=float((g.val_macro_f1 == 1).mean()),
                     d_val_vs_c0=dv.mean(), indistinguishable_val=bool(abs(dv.mean()) < fl[P]["delta_mean15"]),
                     n_selected=int(sum(SEL[(P, m, r, k)] == cid for r, k in SF)),
                     test_f1_mean_t0=tt.test_macro_f1.mean(), test_f1_sd_t0=tt.test_macro_f1.std(),
                     d_test_vs_c0_t0=(tt.test_macro_f1.to_numpy() - t0.test_macro_f1.to_numpy()).mean(),
                     mean_epochs=g.n_epochs_run.mean(), mean_train_sec=g.train_sec.mean()))
abl = pd.DataFrame(rows)
abl.insert(abl.columns.get_loc("d_val_vs_c0") + 1, "delta_floor", abl.protocol.map(lambda P: fl[P]["delta_mean15"]))
abl.to_csv(RES / "ablation_tables.csv", index=False)

# selection stability
st = pd.DataFrame([dict(protocol=s["protocol"], method=s["method"], modal=s["modal"], modal_label=s["modal_label"],
                        modal_share=s["modal_share"], n_distinct=sum(v > 0 for v in s["histogram"].values()),
                        share_c0=s["histogram"]["c0"] / NF, **{f"n_{c}": s["histogram"][c] for c in p13.CIDS})
                   for s in sel["stability"]])
ties = pd.DataFrame(sel["cells"]).groupby(["protocol", "method"]).tie_on_val_f1.apply(lambda x: (x > 1).mean())
st = st.merge(ties.rename("share_cells_with_val_tie").reset_index(), on=["protocol", "method"])
st.to_csv(RES / "ablation_stability.csv", index=False)

# ------------------------------------------------------------------ tuned arm metrics vs frozen (Phase 9 fixed)
fr = pd.read_csv(RES / "d1b_metrics.csv").query("arm == 'fixed'").assign(arm="frozen")
rows = []
for P in ("P3", "P2"):
    for m in M:
        for r, k in SF:
            cid = SEL[(P, m, r, k)]
            for t in (0, 1, 2):
                mt, _ = metrics(P, p13.run_name(m, cid), r, k, t)
                rows.append(dict(arm="tuned", protocol=P, method=m, rep=r, fold=k, t=t, cid=cid, **mt))
tu = pd.DataFrame(rows)
df = pd.concat([fr[["arm", "protocol", "method", "rep", "fold", "t"] + COLS].assign(cid="c0"), tu],
               ignore_index=True)
df.to_csv(RES / "d1_tuned_metrics.csv", index=False)
sa = df.groupby(["arm", "protocol", "method", "rep", "fold"])[COLS].mean().reset_index()
g = sa.groupby(["arm", "protocol", "method"])
summ = g[COLS].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reset_index()


def vec(arm, P, m, met):
    return sa[(sa.arm == arm) & (sa.protocol == P) & (sa.method == m)].sort_values(["rep", "fold"])[met].to_numpy()


trows = []
for P in ("P3", "P2"):
    ratio = nb_ratio(cfg, P)
    for met in ["macro_f1", "accuracy", "ictal_recall"] + (["roc_auc"] if P == "P2" else []):
        block = [dict(test="tuned_vs_frozen", protocol=P, metric=met, method_a=m, method_b=m, arm_a="tuned",
                      arm_b="frozen", ratio=ratio,
                      **corrected_resampled_ttest(vec("tuned", P, m, met), vec("frozen", P, m, met), ratio))
                 for m in M]
        for x, ph in zip(block, holm([x["p"] for x in block])):
            x["p_holm"] = ph; x["sig_0.05"] = bool(ph < 0.05)
        pairs = [dict(test="pair_tuned", protocol=P, metric=met, method_a=a, method_b=b, arm_a="tuned",
                      arm_b="tuned", ratio=ratio,
                      **corrected_resampled_ttest(vec("tuned", P, a, met), vec("tuned", P, b, met), ratio))
                 for a, b in combinations(M, 2)]
        for x, ph in zip(pairs, holm([x["p"] for x in pairs])):
            x["p_holm"] = ph; x["sig_0.05"] = bool(ph < 0.05)
        trows += block + pairs
tt = pd.DataFrame(trows)
tt.to_csv(RES / "stats_ttest_d1_tuned.csv", index=False)

# decision comparison inside the tuned arm (secondary; Phase 9 decision is unchanged)
dec = {}
for P in ("P3", "P2"):
    s = summ[(summ.arm == "tuned") & (summ.protocol == P)].set_index("method").macro_f1_mean
    R, B = s[REPS_M].idxmax(), s[BASES].idxmax()
    row = tt[(tt.test == "pair_tuned") & (tt.protocol == P) & (tt.metric == "macro_f1") &
             (((tt.method_a == R) & (tt.method_b == B)) | ((tt.method_a == B) & (tt.method_b == R)))].iloc[0]
    sign = 1 if row.method_a == R else -1
    dec[P] = dict(best_rep=R, best_base=B, f1_rep=float(s[R]), f1_base=float(s[B]), delta=float(s[R] - s[B]),
                  p=float(row.p), p_holm=float(row.p_holm), nb_mean_diff=float(sign * row.mean_diff))
d = tt[(tt.test == "tuned_vs_frozen") & (tt.metric == "macro_f1")][["protocol", "method_a", "mean_diff", "p",
                                                                      "p_holm"]]
d.columns = ["protocol", "method", "d_tuned_minus_frozen", "p_tuned_vs_frozen", "p_holm_tuned_vs_frozen"]
summ = summ.merge(d, on=["protocol", "method"], how="left")
summ = summ.merge(st[["protocol", "method", "modal", "modal_label", "modal_share", "share_c0"]].assign(arm="tuned"),
                  on=["arm", "protocol", "method"], how="left")
summ.to_csv(RES / "d1_tuned_summary.csv", index=False)
(RES / "d1_tuned_decision.json").write_text(json.dumps(dict(
    note="Secondary (`tuned` label). The pre-registered Phase 9 decision (frozen parameters) is unchanged.",
    selection_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), **dec), indent=1))

# ------------------------------------------------------------------ figures
COL = dict(zip(M, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))   # as Phases 9-12
INK, INK2 = "#222222", "#666666"
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


for P, name in (("P3", "ablation_candidates"), ("P2", "ablation_candidates_p2")):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    for ax, m in zip(axes.ravel(), M):
        a = abl[(abl.protocol == P) & (abl.method == m)].set_index("cid").loc[p13.CIDS]
        x = np.arange(len(a))
        base = a.loc["c0", "val_f1_mean"]
        ax.axhspan(base - fl[P]["delta_mean15"], base + fl[P]["delta_mean15"], color="#dddddd", lw=0, zorder=0)
        ax.bar(x - 0.18, a.val_f1_mean, 0.34, color=COL[m], label="internal val (selection)", zorder=2)
        ax.bar(x + 0.18, a.test_f1_mean_t0, 0.34, color="white", edgecolor=COL[m], hatch="////", lw=0.8,
               label="test, t=0 (descriptive)", zorder=2)
        for xi, n in zip(x, a.n_selected):
            ax.text(xi, 0.705, str(n), ha="center", va="bottom", fontsize=6, color=INK2)
        ax.set_xticks(x, [lab.replace(" (frozen)", "*") for lab in a.label], rotation=55, ha="right", fontsize=5.5)
        ax.set_title(LABEL[m], fontsize=7.5)
        ax.set_ylim(0.70, 1.005)
    axes[0, 0].set_ylabel("Macro-F1 (mean of 15 split-folds)")
    axes[1, 0].set_ylabel("Macro-F1 (mean of 15 split-folds)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=7)
    fig.text(0.01, 0.005, f"{P}. * frozen default. Grey band: c0 val ± retraining floor δ = {fl[P]['delta_mean15']:.3f}."
             " Numbers above axis: times selected (of 15).", fontsize=5.5, color=INK2)
    fig.subplots_adjust(top=0.9)
    save(fig, name)

# selection histogram heatmap
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
for ax, P in zip(axes, ("P3", "P2")):
    H = np.array([[st[(st.protocol == P) & (st.method == m)][f"n_{c}"].iloc[0] for c in p13.CIDS] for m in M])
    ax.imshow(H, cmap="Blues", vmin=0, vmax=NF, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if H[i, j]:
                ax.text(j, i, H[i, j], ha="center", va="center", fontsize=6.5,
                        color="white" if H[i, j] > NF / 2 else INK)
    ax.set_xticks(range(7), ["c0*"] + p13.CIDS[1:6] + ["c6 (no filter)"], fontsize=6)
    ax.set_yticks(range(len(M)), [LABEL[m] for m in M], fontsize=6.5)
    ax.grid(False)
    ax.set_title(f"{P}: candidate selected per split-fold (of {NF})", fontsize=7.5)
save(fig, "ablation_selection")

# tuned vs frozen
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
for ax, P in zip(axes, ("P3", "P2")):
    for i, m in enumerate(M):
        a, b = vec("frozen", P, m, "macro_f1"), vec("tuned", P, m, "macro_f1")
        for y0, y1 in zip(a, b):
            ax.plot([i - 0.15, i + 0.15], [y0, y1], color="#cccccc", lw=0.5, zorder=1)
        ax.scatter(np.full(NF, i - 0.15), a, s=9, color="white", edgecolor=COL[m], lw=0.8, zorder=2)
        ax.scatter(np.full(NF, i + 0.15), b, s=9, color=COL[m], zorder=2)
        ax.plot([i - 0.28, -0.02 + i], [a.mean()] * 2, color=INK, lw=1.2)
        ax.plot([i + 0.02, i + 0.28], [b.mean()] * 2, color=INK, lw=1.2)
    ax.set_xticks(range(len(M)), [LABEL[m] for m in M], rotation=25, ha="right", fontsize=6.5)
    ax.set_title(f"{P}: frozen (open) vs tuned (filled), seed-mean per split-fold", fontsize=7.5)
    ax.set_ylabel("Test macro-F1")
save(fig, "ablation_tuned_vs_frozen")

pd.set_option("display.width", 250)
print(json.dumps(fl, indent=1))
print(st[["protocol", "method", "modal", "modal_label", "modal_share", "share_c0", "share_cells_with_val_tie"]]
      .round(3).to_string(index=False))
print(summ[["arm", "protocol", "method", "macro_f1_mean", "macro_f1_std", "d_tuned_minus_frozen",
            "p_holm_tuned_vs_frozen"]].round(4).to_string(index=False))
print(json.dumps(dec, indent=1))

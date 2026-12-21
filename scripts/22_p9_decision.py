"""Phase 9 decision gate (pre-registered rule, docs/reports/preregistration_phase9.md §5) + figures.

Inputs: d1b_summary.csv, stats_ttest_d1b.csv, stats_bootstrap_d1b.csv, d3b_noise.csv, d2b_cost.csv.
Outputs: docs/results/phase9_decision.json, docs/results/stats_ttest_d3b.csv,
docs/figures/{d1b_macro_f1_ci, d2b_pareto, d3b_snr_f1, rep_examples_p9}.{png,pdf}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg01.config import docs_root, load_config  # noqa: E402
from eeg01.data import crop, list_segments, load_raw, preprocess  # noqa: E402
from eeg01.phase9 import BASES, LABEL, METHODS, REPS_M, nb_ratio  # noqa: E402
from eeg01.reps import IMAGE_METHODS  # noqa: E402
from eeg01.stats import corrected_resampled_ttest, holm  # noqa: E402
from eeg01.train import git_info  # noqa: E402

cfg = load_config()
DOCS = docs_root(cfg)
RES, FIG = DOCS / "results", DOCS / "figures"
ARM, P = "lr_tuned", "P3"
summ = pd.read_csv(RES / "d1b_summary.csv")
tt = pd.read_csv(RES / "stats_ttest_d1b.csv")
bs = pd.read_csv(RES / "stats_bootstrap_d1b.csv")
d3 = pd.read_csv(RES / "d3b_noise.csv", dtype={"snr": str})
cost = pd.read_csv(RES / "d2b_cost.csv").set_index("method")


def mean_f1(arm, prot, m):
    return float(summ.query("arm == @arm and protocol == @prot and method == @m").macro_f1_mean.iloc[0])


def pair_row(df, a, b):
    q = df[((df.method_a == a) & (df.method_b == b)) | ((df.method_a == b) & (df.method_b == a))]
    assert len(q) == 1, (a, b, len(q))
    row = q.iloc[0].to_dict()
    sign = 1 if row["method_a"] == a else -1
    return row, sign


# ---------------- clean outcome
f1 = {m: mean_f1(ARM, P, m) for m in METHODS}
R = max(REPS_M, key=f1.get)
B = max(BASES, key=f1.get)
trow, sg = pair_row(tt.query("arm == @ARM and protocol == @P and metric == 'macro_f1'"), R, B)
brow, sb = pair_row(bs.query("kind == 'pair' and arm == @ARM and protocol == @P"), R, B)
delta = f1[R] - f1[B]
ci = sorted([sb * brow["ci_lo"], sb * brow["ci_hi"]])
p_holm = float(trow["p_holm"])
if p_holm < 0.05:
    clean = "REP_SUPERIOR" if delta > 0 else "BASELINE_SUPERIOR"
else:
    clean = "COMPETITIVE" if (ci[0] >= -0.02 and ci[1] <= 0.02) else "INCONCLUSIVE"

# ---------------- noise axis: each representation vs both baselines at 20 and 10 dB (Holm over 16)
ratio = nb_ratio(cfg, P)
dn = d3[(d3.arm == ARM) & (d3.protocol == P)]
nrows = []
for snr in ("20", "10"):
    for r_ in REPS_M:
        for b_ in BASES:
            v = lambda m: dn[(dn.method == m) & (dn.snr == snr)].sort_values(["rep", "fold"]).macro_f1.to_numpy()  # noqa
            nrows.append(dict(arm=ARM, protocol=P, snr=snr, rep_method=r_, baseline=b_,
                              f1_rep=float(v(r_).mean()), f1_base=float(v(b_).mean()),
                              **corrected_resampled_ttest(v(r_), v(b_), ratio)))
nt = pd.DataFrame(nrows)
nt["p_holm"] = holm(nt.p.to_numpy())
nt["rep_better_sig"] = (nt.p_holm < 0.05) & (nt.mean_diff > 0)
nt.to_csv(RES / "stats_ttest_d3b.csv", index=False)
noise_adv = sorted({f"{r_}@{snr}dB" for (snr, r_), g in nt.groupby(["snr", "rep_method"])
                    if g.rep_better_sig.all() and len(g) == len(BASES)})

# ---------------- cost axis: e2e <= 0.5x both baselines with non-overlapping IQR (CPU-1 or GPU)
cost_adv = []
for r_ in REPS_M:
    for dv in ("cpu1", "gpu"):
        ok = all(cost.loc[r_, f"e2e_{dv}_ms_median"] <= 0.5 * cost.loc[b_, f"e2e_{dv}_ms_median"]
                 and cost.loc[r_, f"e2e_{dv}_ms_q3"] < cost.loc[b_, f"e2e_{dv}_ms_q1"] for b_ in BASES)
        if ok:
            cost_adv.append(f"{r_}@{dv}")

other = bool(noise_adv or cost_adv)
if clean in ("COMPETITIVE", "REP_SUPERIOR"):
    scen = "A+" if clean == "REP_SUPERIOR" else "A"
else:
    scen = "B" if other else "C"
dec = dict(
    scenario=scen, clean_outcome=clean, primary=dict(protocol=P, arm=ARM, metric="macro_f1"),
    best_representation=R, best_baseline=B, f1_best_representation=f1[R], f1_best_baseline=f1[B],
    delta=delta, p_raw=float(trow["p"]), p_holm=p_holm, bootstrap_ci95=ci, equivalence_margin=0.02,
    mean_macro_f1=f1, noise_advantage=noise_adv, cost_advantage=cost_adv,
    noise_tests=nt[["snr", "rep_method", "baseline", "f1_rep", "f1_base", "mean_diff", "p", "p_holm"]]
    .round(6).to_dict("records"),
    e2e_ms={m: dict(cpu1=float(cost.loc[m, "e2e_cpu1_ms_median"]), gpu=float(cost.loc[m, "e2e_gpu_ms_median"]))
            for m in METHODS},
    preregistration="docs/reports/preregistration_phase9.md", git=git_info(cfg))
(RES / "phase9_decision.json").write_text(json.dumps(dec, indent=1))
print(json.dumps({k: dec[k] for k in ("scenario", "clean_outcome", "best_representation", "best_baseline", "delta",
                                      "p_holm", "bootstrap_ci95", "noise_advantage", "cost_advantage")}, indent=1))

# ================================================================ figures
COL = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))  # validated slots 1-6
MRK = dict(zip(METHODS, ["o", "s", "^", "D", "P", "X"]))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


# 1) macro-F1 point + bootstrap CI, both protocols, both arms
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, prot in zip(axes, ("P3", "P2")):
    for j, m in enumerate(METHODS):
        for arm, dx, fill in (("fixed", -0.15, False), ("lr_tuned", 0.15, True)):
            q = bs.query("kind == 'method' and arm == @arm and protocol == @prot and method_a == @m").iloc[0]
            ax.errorbar(j + dx, q.estimate, yerr=[[q.estimate - q.ci_lo], [q.ci_hi - q.estimate]], fmt=MRK[m],
                        ms=6, color=COL[m], mfc=COL[m] if fill else "white", mew=1.4, elinewidth=1.4, capsize=0)
    ax.set_xticks(range(len(METHODS)), [LABEL[m] for m in METHODS], rotation=30, ha="right")
    ax.set_title(f"{prot}  (filled: lr-tuned, open: fixed lr)", fontsize=8)
    ax.set_ylabel("Macro-F1 (mean, 95% bootstrap CI)")
    ax.axvline(3.5, color="#bbbbbb", lw=0.8, ls="--")
save(fig, "d1b_macro_f1_ci")

# 2) Pareto: P3 tuned macro-F1 vs end-to-end time (CPU-1 and GPU)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, dv, lab in zip(axes, ("cpu1", "gpu"), ("single-core CPU", "GPU")):
    xs = {m: cost.loc[m, f"e2e_{dv}_ms_median"] for m in METHODS}
    for m in METHODS:
        ax.scatter(xs[m], f1[m], s=46, marker=MRK[m], color=COL[m], edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(LABEL[m], (xs[m], f1[m]), xytext=(5, 3), textcoords="offset points", fontsize=7, color="#333333")
    front, best = [], -1
    for m in sorted(METHODS, key=xs.get):
        if f1[m] > best:
            front.append(m); best = f1[m]
    ax.plot([xs[m] for m in front], [f1[m] for m in front], color="#999999", lw=1, ls=":", zorder=1)
    ax.set_xscale("log"); ax.set_xlabel(f"End-to-end inference, batch 1, {lab} (ms, median)")
axes[0].set_ylabel("P3 macro-F1 (lr-tuned)")
save(fig, "d2b_pareto")

# 3) SNR -> macro-F1 (tuned arm)
lv = ["clean", "30", "20", "10"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, prot in zip(axes, ("P3", "P2")):
    s = d3[(d3.arm == ARM) & (d3.protocol == prot)].groupby(["method", "snr"]).macro_f1.mean()
    for m in METHODS:
        y = [s.loc[(m, x)] for x in lv]
        ax.plot(range(4), y, marker=MRK[m], ms=5, lw=2, color=COL[m], label=LABEL[m], mec="white", mew=0.8)
    ax.set_xticks(range(4), ["clean", "30 dB", "20 dB", "10 dB"]); ax.set_title(prot, fontsize=8)
axes[0].set_ylabel("Macro-F1 (lr-tuned, mean of 15 split-folds)")
axes[1].legend(frameon=False, fontsize=7, loc="lower left")
save(fig, "d3b_snr_f1")

# 4) example images incl. STFT (a priori segments Z001, N001, S001; Connectogram v2)
EX = [("Healthy (Z001)", "Z001"), ("Interictal (N001)", "N001"), ("Ictal (S001)", "S001")]
segs = {sid: p for sid, _, p in list_segments(cfg)}
fig, ax = plt.subplots(5, 3, figsize=(6.0, 10))
for j, (title, sid) in enumerate(EX):
    x = preprocess(crop(load_raw(segs[sid]), cfg["data"]["n_samples"]), cfg)
    for i, m in enumerate(["connectogram", "nvg", "hvg", "rp", "stft"]):
        ax[i, j].imshow(IMAGE_METHODS[m].transform(x)); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[i, j].grid(False)
        if i == 0:
            ax[i, j].set_title(title, fontsize=9)
        if j == 0:
            ax[i, j].set_ylabel(LABEL[m] if m != "stft" else "STFT (0-85 Hz)")
save(fig, "rep_examples_p9")
print("figures written")

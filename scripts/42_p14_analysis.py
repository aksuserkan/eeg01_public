"""Phase 14 analysis: H1 (band sweep), H2 (pooling), structure <-> prediction (A.5), H3 (noise-aware training), figures.

Inputs: structural_band_runs.csv, data_root/analysis/phase14/structural_pairs.csv.gz, D3b/D3c/band predictions of the
`lr_tuned` arm (t = 0), noise_aware_runs.csv, d3b_noise.csv / d3c_noise.csv (lr_tuned) for condition-level ΔF1.
Outputs (docs/results): structural_band_summary.csv, structural_band_structure.csv, structural_h1.csv,
structural_h2.csv, structural_flip.csv, structural_condition_level.csv, noise_aware_summary.csv, noise_aware_tests.csv,
noise_aware_decision.json; figures band_sweep(_p2), stability_vs_delta_f1, noise_aware_gain (png + pdf).
Pre-registration: docs/reports/preregistration_phase14.md.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import friedmanchisquare, rankdata, spearmanr  # noqa: E402

from eeg01 import phase14 as p14  # noqa: E402
from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.noise import BAND_CENTERS_HZ, TYPES  # noqa: E402
from eeg01.phase9 import LABEL, METHODS, arm_dir, load_selection, nb_ratio, split_folds  # noqa: E402
from eeg01.stats import corrected_resampled_ttest, holm  # noqa: E402

cfg = load_config()
RES, FIG = docs_root(cfg) / "results", docs_root(cfg) / "figures"
SF = split_folds(cfg)
BANDS = [f"{fc:.2f}" for fc in BAND_CENTERS_HZ]
HIGH, LOW = BANDS[-3:], BANDS[:3]
B = 2000
rng0 = np.random.default_rng(0)
COL = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
MRK = dict(zip(METHODS, ["o", "s", "^", "D", "P", "X"]))
INK, INK2 = "#222222", "#666666"
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def sfvec(df, col):
    return df.sort_values(["rep", "fold"])[col].to_numpy()


# ====================================================================== A.3 band sweep (H1)
br = pd.read_csv(RES / "structural_band_runs.csv", dtype={"band": str})
bs = br.groupby(["protocol", "method", "rep", "fold", "band"])[["macro_f1", "shift_rate", "ictal_recall"]].mean()
bs = bs.reset_index()
cl = bs[bs.band == "clean"].set_index(["protocol", "method", "rep", "fold"])
ix = bs.set_index(["protocol", "method", "rep", "fold"]).index
bs["delta_f1"] = cl.loc[ix, "macro_f1"].to_numpy() - bs.macro_f1.to_numpy()
g = bs.groupby(["protocol", "method", "band"])
bsum = g[["macro_f1", "delta_f1", "shift_rate"]].agg(["mean", "std"])
bsum.columns = [f"{a}_{b}" for a, b in bsum.columns]
bsum = bsum.reset_index()
bsum.to_csv(RES / "structural_band_summary.csv", index=False)

h1 = []
for P in ("P3", "P2"):
    ratio = nb_ratio(cfg, P)
    blk = []
    for m in METHODS:
        q = bs[(bs.protocol == P) & (bs.method == m)]
        hi = q[q.band.isin(HIGH)].groupby(["rep", "fold"]).shift_rate.mean().reset_index()
        lo = q[q.band.isin(LOW)].groupby(["rep", "fold"]).shift_rate.mean().reset_index()
        t = corrected_resampled_ttest(sfvec(hi, "shift_rate"), sfvec(lo, "shift_rate"), ratio)
        blk.append(dict(protocol=P, method=m, shift_high=hi.shift_rate.mean(), shift_low=lo.shift_rate.mean(),
                        shift_clean=q[q.band == "clean"].shift_rate.mean(), **t))
    for x, ph in zip(blk, holm([x["p"] for x in blk])):
        x["p_holm"] = ph
        x["h1_supported"] = bool(P == "P3" and x["mean_diff"] > 0 and ph < 0.05)
    h1 += blk
h1 = pd.DataFrame(h1)
h1.to_csv(RES / "structural_h1.csv", index=False)
n_h1 = int(h1[h1.protocol == "P3"].h1_supported.sum())

# ====================================================================== structure pairs
pairs = pd.read_csv(data_root(cfg) / "analysis" / "phase14" / "structural_pairs.csv.gz")
pairs["snr"] = pairs.snr.astype(str)
bstr = pairs[pairs.kind.str.startswith("band")].groupby(["method", "kind"])[["primary", "img_1m_ssim", "img_frob"]]
bstr.median().reset_index().to_csv(RES / "structural_band_structure.csv", index=False)


def cluster_index(seg):
    codes, uniq = pd.factorize(seg)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
    return groups


def boot_stat(groups, fn, B=B, seed=0):
    rng = np.random.default_rng(seed)
    n = len(groups)
    out = np.empty(B)
    for b in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, n, n)])
        out[b] = fn(idx)
    return np.percentile(out, [2.5, 97.5])


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def auroc(score, y):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ====================================================================== H2 (pooling)
h2 = []
cond_mask = ~pairs.kind.str.startswith("band") | (pairs.realization == 0)
for m in ["nvg", "hvg", "rp", "connectogram", "stft"]:
    q = pairs[(pairs.method == m) & cond_mask].reset_index(drop=True)
    a, b = q.primary.to_numpy(), q.img_1m_ssim.to_numpy()
    groups = cluster_index(q.seg_id.to_numpy())
    lo, hi = boot_stat(groups, lambda i: rho(a[i], b[i]))
    r_ = rho(a, b)
    h2.append(dict(method=m, raw_metric=p14.PRIMARY[m], image_metric="1-SSIM", n_pairs=len(q), rho=r_, ci_lo=lo,
                   ci_hi=hi, rho_frob=rho(a, q.img_frob.to_numpy()),
                   median_raw_change=float(np.median(a)), median_img_change=float(np.median(b)),
                   h2_supported=bool(m in ("nvg", "hvg") and hi < 0.5), role="test" if m in ("nvg", "hvg") else "reference"))
h2 = pd.DataFrame(h2)
h2.to_csv(RES / "structural_h2.csv", index=False)

# ====================================================================== A.5 structure <-> prediction (t = 0, lr_tuned)
sel = load_selection(cfg)
prow = []
for P in ("P3", "P2"):
    for m in METHODS:
        for r, k in SF:
            d = arm_dir(cfg, sel, "lr_tuned", P, m, r, k, 0)
            oof = pd.read_csv(d / "oof_pred.csv").set_index("seg_id")
            yt = oof.y_true
            pc = [f"prob_{c}" for c in range((3 if P == "P3" else 2))]
            b_ = pd.read_csv(d / "d3b_pred.csv", dtype={"snr": str})
            b_ = b_[b_.snr != "clean"].assign(kind="awgn")
            c_ = pd.read_csv(d / "d3c_pred.csv", dtype={"snr": str}).rename(columns={"type": "kind"})
            c_ = c_[c_.kind != "clean"]
            n_ = pd.read_csv(d / "band_pred.csv", dtype={"band": str})
            n_ = n_[(n_.band != "clean") & (n_.realization == 0)].assign(kind=lambda z: "band" + z.band, snr="10")
            pr = pd.concat([b_, c_, n_], ignore_index=True)[["seg_id", "kind", "snr", "realization", "y_pred"] + pc]
            ytr = yt.loc[pr.seg_id].to_numpy()
            p_true_n = pr[pc].to_numpy()[np.arange(len(pr)), ytr]
            p_true_c = oof.loc[pr.seg_id, pc].to_numpy()[np.arange(len(pr)), ytr]
            pr = pr.assign(protocol=P, method=m, rep=r, fold=k,
                           flip=pr.y_pred.to_numpy() != oof.loc[pr.seg_id, "y_pred"].to_numpy(),
                           dp_true=p_true_c - p_true_n)
            prow.append(pr[["protocol", "method", "rep", "fold", "seg_id", "kind", "snr", "realization", "flip",
                            "dp_true"]])
pred = pd.concat(prow, ignore_index=True)
mm = pred.merge(pairs, on=["seg_id", "kind", "snr", "realization", "method"], how="left", validate="many_to_one")
assert mm.primary.notna().all()
fl = []
for (P, m), q in mm.groupby(["protocol", "method"]):
    q = q.reset_index(drop=True)
    groups = cluster_index(q.seg_id.to_numpy())
    s_, f_, dp = q.primary.to_numpy(), q.flip.to_numpy(), q.dp_true.to_numpy()
    row = dict(protocol=P, method=m, raw_metric=p14.PRIMARY[m], n=len(q), flip_rate=float(f_.mean()),
               rho_raw_dp=rho(s_, dp), auroc_raw_flip=auroc(s_, f_))
    row["rho_raw_dp_ci"] = list(boot_stat(groups, lambda i: rho(s_[i], dp[i]), seed=1))
    row["auroc_raw_flip_ci"] = list(boot_stat(groups, lambda i: auroc(s_[i], f_[i]), seed=2))
    if m != "resnet1d":
        im = q.img_1m_ssim.to_numpy()
        row.update(rho_img_dp=rho(im, dp), auroc_img_flip=auroc(im, f_))
        row["rho_img_dp_ci"] = list(boot_stat(groups, lambda i: rho(im[i], dp[i]), seed=3))
        row["auroc_img_flip_ci"] = list(boot_stat(groups, lambda i: auroc(im[i], f_[i]), seed=4))
    fl.append(row)
    print(f"flip {P} {m}: rho {row['rho_raw_dp']:.3f} AUROC {row['auroc_raw_flip']:.3f}", flush=True)
fl = pd.DataFrame(fl)
for c in [c for c in fl.columns if c.endswith("_ci")]:
    fl[c.replace("_ci", "_lo")] = fl[c].map(lambda v: v[0] if isinstance(v, list) else np.nan)
    fl[c.replace("_ci", "_hi")] = fl[c].map(lambda v: v[1] if isinstance(v, list) else np.nan)
fl.drop(columns=[c for c in fl.columns if c.endswith("_ci")]).to_csv(RES / "structural_flip.csv", index=False)

# condition-level: median structure change vs ΔF1 (lr_tuned arm, seed-avg, P3/P2)
d3c = pd.read_csv(RES / "d3c_noise.csv", dtype={"snr": str}).query("arm == 'lr_tuned' and type != 'clean'")
d3b = pd.read_csv(RES / "d3b_noise.csv", dtype={"snr": str}).query("arm == 'lr_tuned' and snr != 'clean'")
dF = pd.concat([d3c.groupby(["protocol", "method", "type", "snr"]).delta_f1.mean().reset_index()
                .rename(columns={"type": "kind"}),
                d3b.groupby(["protocol", "method", "snr"]).delta_f1.mean().reset_index().assign(kind="awgn"),
                bsum[bsum.band != "clean"].assign(kind=lambda z: "band" + z.band, snr="10")
                .rename(columns={"delta_f1_mean": "delta_f1"})[["protocol", "method", "kind", "snr", "delta_f1"]]],
               ignore_index=True)
cs = pairs[cond_mask].groupby(["method", "kind", "snr"])[["primary", "img_1m_ssim"]].median().reset_index()
cond = dF.merge(cs, on=["method", "kind", "snr"], how="inner")
cond.to_csv(RES / "structural_condition_level.csv", index=False)

# ====================================================================== B: H3
nr = pd.read_csv(RES / "noise_aware_runs.csv", dtype={"snr": str})
na = nr.groupby(["arm", "protocol", "method", "rep", "fold", "type", "snr"])[["macro_f1", "shift_rate"]].mean()
na = na.reset_index()
nsum = na.groupby(["arm", "protocol", "method", "type", "snr"])[["macro_f1", "shift_rate"]].agg(["mean", "std"])
nsum.columns = [f"{a}_{b}" for a, b in nsum.columns]
nsum.reset_index().to_csv(RES / "noise_aware_summary.csv", index=False)
f10 = na[na.snr == "10"].groupby(["arm", "protocol", "method", "rep", "fold"]).macro_f1.mean().reset_index()
fcl = na[na.snr == "clean"][["arm", "protocol", "method", "rep", "fold", "macro_f1"]]
tests, dec = [], {}
for P in ("P3", "P2"):
    ratio = nb_ratio(cfg, P)
    for name, src in (("recovery_F1_10", f10), ("clean_cost", fcl)):
        blk = []
        for m in METHODS:
            a = sfvec(src[(src.arm == "noise_aug") & (src.protocol == P) & (src.method == m)], "macro_f1")
            b = sfvec(src[(src.arm == "clean_only") & (src.protocol == P) & (src.method == m)], "macro_f1")
            blk.append(dict(protocol=P, quantity=name, method=m, aug_mean=a.mean(), clean_only_mean=b.mean(),
                            **corrected_resampled_ttest(a, b, ratio)))
        for x, ph in zip(blk, holm([x["p"] for x in blk])):
            x["p_holm"] = ph; x["sig_0.05"] = bool(ph < 0.05)
        tests += blk
    sp_, fr = {}, {}
    for arm in ("clean_only", "noise_aug"):
        M = np.stack([sfvec(f10[(f10.arm == arm) & (f10.protocol == P) & (f10.method == m)], "macro_f1")
                      for m in METHODS], axis=1)
        mu = M.mean(0)
        sp_[arm] = float(mu.max() - mu.min())
        fr[arm] = dict(chi2=float(friedmanchisquare(*M.T).statistic), p=float(friedmanchisquare(*M.T).pvalue),
                       means={m: float(v) for m, v in zip(METHODS, mu)})
    ratio_sp = sp_["noise_aug"] / sp_["clean_only"]
    if ratio_sp <= 0.5 and fr["noise_aug"]["p"] >= 0.05:
        out = "POLICY_EXPLAINS"
    elif fr["noise_aug"]["p"] < 0.05 and ratio_sp > 0.5:
        out = "REP_DIFF_PERSISTS"
    else:
        out = "MIXED"
    dec[P] = dict(spread_clean_only=sp_["clean_only"], spread_noise_aug=sp_["noise_aug"], spread_ratio=ratio_sp,
                  friedman=fr, outcome=out)
tests = pd.DataFrame(tests)
tests.to_csv(RES / "noise_aware_tests.csv", index=False)
aug_share = []
from eeg01.train import AUG_SUFFIX, run_dir  # noqa: E402
n_dirty = 0
for P in ("P3", "P2"):
    for m in METHODS:
        for r, k in SF:
            d = run_dir(cfg, P, m + AUG_SUFFIX, r, k, cfg["train"]["lr"], 0)
            aug_share.append(json.loads((d / "aug_log.json").read_text())["noisy_share"])
            n_dirty += json.loads((d / "config.json").read_text())["git"]["dirty"]
(RES / "noise_aware_decision.json").write_text(json.dumps(dict(
    rule="POLICY_EXPLAINS: spread(aug) <= 0.5 spread(clean_only) and Friedman p(aug) >= 0.05; REP_DIFF_PERSISTS: "
         "Friedman p(aug) < 0.05 and spread ratio > 0.5; else MIXED. F1_10 = macro-F1 at 10 dB, mean of AWGN + 4 types.",
    primary="P3", **dec, h1_methods_supported_P3=n_h1, h1_overall=bool(n_h1 >= 4),
    h2=h2[h2.role == "test"][["method", "rho", "ci_lo", "ci_hi", "h2_supported"]].to_dict("records"),
    noisy_share_mean=float(np.mean(aug_share)), n_aug_runs=len(aug_share), n_aug_runs_dirty=int(n_dirty)),
    indent=1))

# ====================================================================== figures
fcs = np.array(BAND_CENTERS_HZ)
for P, name in (("P3", "band_sweep"), ("P2", "band_sweep_p2")):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for m in METHODS:
        q = bsum[(bsum.protocol == P) & (bsum.method == m)].set_index("band")
        kw = dict(color=COL[m], marker=MRK[m], ms=3.5, lw=1.5, label=LABEL[m])
        ax[0].plot(fcs, q.loc[BANDS, "delta_f1_mean"], **kw)
        ax[1].plot(fcs, q.loc[BANDS, "shift_rate_mean"], **kw)
        ax[1].axhline(q.loc["clean", "shift_rate_mean"], color=COL[m], lw=0.6, ls=":")
        s = pairs[(pairs.method == m) & pairs.kind.str.startswith("band")].groupby("kind").primary.median()
        s = s.loc[["band" + b for b in BANDS]].to_numpy()
        ax[2].plot(fcs, s / s.max(), **kw)
    ax[0].set_ylabel("ΔF1 (clean − noisy)")
    ax[1].set_ylabel("Non-Healthy → Healthy rate" if P == "P3" else "Interictal → Ictal rate")
    ax[2].set_ylabel("Raw-structure change (÷ max over bands)")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("Noise band centre (Hz), 1 octave, 10 dB")
        a.set_xticks([1, 3, 10, 30, 80], ["1", "3", "10", "30", "80"])
    ax[0].legend(frameon=False, fontsize=6, ncol=2)
    fig.suptitle(f"{P}: band sweep (lr_tuned arm, 3 seeds × 2 realizations; dotted = clean)", fontsize=7.5)
    save(fig, name)

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4))
for ax, m in zip(axes.ravel(), METHODS):
    q = cond[(cond.protocol == "P3") & (cond.method == m)]
    for kind, mk in (("awgn", "o"), *[(t, "s") for t in TYPES]):
        z = q[q.kind == kind]
        ax.scatter(z.primary, z.delta_f1, s=12, marker=mk, color=COL[m], alpha=0.9 if kind == "awgn" else 0.45,
                   edgecolor="none")
    z = q[q.kind.str.startswith("band")]
    ax.scatter(z.primary, z.delta_f1, s=12, marker="^", facecolor="white", edgecolor=COL[m], lw=0.8)
    r_ = spearmanr(q.primary, q.delta_f1).statistic
    ax.set_title(f"{LABEL[m]} (ρ = {r_:.2f}, {len(q)} conditions)", fontsize=7)
    ax.set_xlabel(p14.PRIMARY[m].replace("_", " "))
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0, 0].set_ylabel("ΔF1, P3"); axes[1, 0].set_ylabel("ΔF1, P3")
fig.text(0.01, 0.005, "Each point = one noise condition (median structure change over segments, mean ΔF1 over split-folds). "
         "● AWGN  ■ Phase 12 types  △ band sweep.\nSupporting association, not causation.", fontsize=5.5,
         color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"stability_vs_delta_f1.{ext}", dpi=300)
plt.close(fig)

LV = ["clean", "30", "20", "10"]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey="row")
for row, P in enumerate(("P3", "P2")):
    for col, arm in enumerate(("clean_only", "noise_aug")):
        ax = axes[row, col]
        for m in METHODS:
            q = na[(na.arm == arm) & (na.protocol == P) & (na.method == m)]
            y = [q[q.snr == "clean"].macro_f1.mean()] + [q[q.snr == v].macro_f1.mean() for v in LV[1:]]
            ax.plot(range(4), y, color=COL[m], marker=MRK[m], ms=3.5, lw=1.5, label=LABEL[m])
        ax.set_xticks(range(4), ["clean", "30 dB", "20 dB", "10 dB"])
        ax.set_title(f"{P}, {arm} (spread at 10 dB = {dec[P]['spread_' + arm]:.3f})", fontsize=7.5)
    axes[row, 0].set_ylabel("Macro-F1 (mean of AWGN + 4 types)")
axes[0, 1].legend(frameon=False, fontsize=6, ncol=2)
save(fig, "noise_aware_gain")

pd.set_option("display.width", 250)
print(h1[["protocol", "method", "shift_low", "shift_high", "shift_clean", "mean_diff", "p_holm", "h1_supported"]]
      .round(4).to_string(index=False))
print(h2[["method", "rho", "ci_lo", "ci_hi", "median_raw_change", "median_img_change", "h2_supported"]]
      .round(4).to_string(index=False))
print(fl[["protocol", "method", "flip_rate", "rho_raw_dp", "auroc_raw_flip", "rho_img_dp", "auroc_img_flip"]]
      .round(3).to_string(index=False))
print(tests[["protocol", "quantity", "method", "clean_only_mean", "aug_mean", "mean_diff", "p_holm"]].round(4)
      .to_string(index=False))
print(json.dumps({P: {k: v for k, v in dec[P].items() if k != "friedman"} | {"friedman_p_aug": dec[P]["friedman"]
                                                                             ["noise_aug"]["p"]} for P in dec},
                 indent=1))

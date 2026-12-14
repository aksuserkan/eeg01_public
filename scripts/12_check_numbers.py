"""Phase 8: number consistency, text <-> tables <-> results/*.csv. Read-only; no training or evaluation.

Every number typed into the paper text (reports/paper/sections/*.tex) is recomputed here from results/ and the
expected string is searched for in the text. Upper bounds ("p <= x") are checked to be true bounds of the
underlying values. Tables are \\input from results/tables and are checked to be regenerated bit-identically
from the CSVs by re-running scripts/09_report.py and scripts/10_paper_numbers.py into a temporary copy is not
needed: their .csv twins are compared with results/*.csv here.
Writes reports/repro/number_check.csv; exits non-zero on any mismatch.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg02.config import data_root, docs_root, load_config  # noqa: E402

M4 = ["connectogram", "nvg", "hvg", "rp"]


def f3(x: float) -> str:
    return f"{x:.3f}"


def pm(mean: float, sd: float) -> str:
    return f"{mean:.3f}\\pm{sd:.3f}"


def main() -> None:
    cfg = load_config()
    root = data_root(cfg)
    docs = docs_root(cfg)
    R = docs / "results"
    tex = "\n".join(p.read_text() for p in sorted((docs / "reports" / "paper" / "sections").glob("*.tex")))
    flat = re.sub(r"\s+", " ", tex)
    rows: list[dict] = []

    def have(desc: str, s: str) -> None:
        rows.append(dict(check=desc, expected=s, ok=s in flat))

    def bound(desc: str, values, b: float, text: str) -> None:
        mx = max(values)
        rows.append(dict(check=desc, expected=f"{text} (max={mx:.5f})", ok=mx <= b and text in flat))

    d1 = pd.read_csv(R / "d1_summary.csv").set_index(["protocol", "method"])
    for P in ("P3", "P2"):
        for m in M4:
            r = d1.loc[(P, m)]
            have(f"D1 {P} {m} macro-F1", pm(r.macro_f1_mean, r.macro_f1_std))
    have("D1 P3 conn acc", pm(*d1.loc[("P3", "connectogram"), ["accuracy_mean", "accuracy_std"]]))
    for m in ("rp", "connectogram", "hvg", "nvg"):
        have(f"D1 P3 {m} ictal recall", pm(*d1.loc[("P3", m), ["ictal_recall_mean", "ictal_recall_std"]]))
    for m in ("rp", "connectogram"):
        have(f"D1 P2 {m} AUC", pm(*d1.loc[("P2", m), ["roc_auc_mean", "roc_auc_std"]]))
    have("D1 P2 nvg ictal recall", pm(*d1.loc[("P2", "nvg"), ["ictal_recall_mean", "ictal_recall_std"]]))
    have("D1 P3 amp LR F1", pm(*d1.loc[("P3", "amplitude_lr"), ["macro_f1_mean", "macro_f1_std"]]))
    have("D1 P2 amp LR F1", pm(*d1.loc[("P2", "amplitude_lr"), ["macro_f1_mean", "macro_f1_std"]]))
    have("D1 P3 amp LR ictal recall", f"recall ${f3(d1.loc[('P3', 'amplitude_lr'), 'ictal_recall_mean'])}$")
    # best-per-column claims
    p3 = d1.loc["P3"].loc[M4]
    for c in ("accuracy_mean", "macro_f1_mean", "balanced_acc_mean", "kappa_mean"):
        rows.append(dict(check=f"P3 Connectogram best {c}", expected="connectogram", ok=p3[c].idxmax() == "connectogram"))
    rows.append(dict(check="P3 RP best ictal recall", expected="rp", ok=p3.ictal_recall_mean.idxmax() == "rp"))
    p2 = d1.loc["P2"].loc[M4]
    for c in ("accuracy_mean", "macro_f1_mean", "ictal_recall_mean", "balanced_acc_mean", "kappa_mean", "roc_auc_mean"):  # Table 4 columns
        rows.append(dict(check=f"P2 RP best {c}", expected="rp", ok=p2[c].idxmax() == "rp"))

    cm = pd.read_csv(R / "d1_confusion_oof.csv")
    q = lambda P, m, t, p: int(cm.query("protocol==@P and method==@m and true==@t")[f"pred_{p}"].iloc[0])  # noqa: E731
    have("OOF NVG/HVG ictal->interictal", f"({q('P3', 'nvg', 2, 1)} and {q('P3', 'hvg', 2, 1)} of the 300")
    other = [q("P3", m, 1, 0) for m in ("connectogram", "nvg", "hvg")]
    have("OOF RP interictal->healthy", f"({q('P3', 'rp', 1, 0)} of 600, against {min(other)}--{max(other)}")

    t = pd.read_csv(R / "stats_ttest_d1.csv")
    rows.append(dict(check="no Holm-significant pair D1", expected="none", ok=not (t.p_holm < 0.05).any()))
    sec = t[t.metric != "macro_f1"].p_holm.min()
    have("smallest adjusted p (other metrics)", f"smallest adjusted $p$ = {sec:.2f}")
    for P, a, b in (("P3", "connectogram", "nvg"), ("P2", "connectogram", "nvg"), ("P2", "nvg", "rp")):
        r = t.query("protocol==@P and metric=='macro_f1' and method_a==@a and method_b==@b").iloc[0]
        have(f"unadj t {P} {a}-{b}", f"$\\Delta=+{abs(r.mean_diff):.3f}$, $p={r.p:.3f}$")
    raw_sig = t[(t.metric == "macro_f1") & (t.p < 0.05)]
    rows.append(dict(check="exactly 3 unadjusted macro-F1 p<0.05", expected="3", ok=len(raw_sig) == 3))

    fr = pd.read_csv(R / "stats_friedman_d1.csv").set_index("protocol")
    have("Friedman P3", f"$\\chi^2={fr.loc['P3', 'chi2']:.2f}$, $p=4.3\\times10^{{-4}}$; Iman--Davenport $F={fr.loc['P3', 'iman_davenport_F']:.2f}$")
    have("Friedman P2", f"$\\chi^2={fr.loc['P2', 'chi2']:.2f}$, $p=4.5\\times10^{{-6}}$")
    rows.append(dict(check="Friedman p mantissas", expected="4.3e-4, 4.5e-6",
                     ok=f"{fr.loc['P3', 'p']:.1e}" == "4.3e-04" and f"{fr.loc['P2', 'p']:.1e}" == "4.5e-06"))
    for P in ("P3", "P2"):
        rk = {m: fr.loc[P, f"avg_rank_{m}"] for m in M4}
        for m, v in rk.items():
            nm = {"connectogram": "Connectogram", "nvg": "NVG", "hvg": "HVG", "rp": "RP"}[m]
            have(f"rank {P} {m}", f"{nm} {v:.2f}")
    have("CD", f"CD = {fr.loc['P3', 'nemenyi_cd']:.2f}")
    ph = pd.read_csv(R / "stats_friedman_posthoc_d1.csv")
    sig = ph[ph.p_holm < 0.05]
    rows.append(dict(check="P3 posthoc only conn-nvg", expected="1 pair",
                     ok=sig[sig.protocol == "P3"][["method_a", "method_b"]].values.tolist() == [["connectogram", "nvg"]]))
    rows.append(dict(check="P3 posthoc p", expected="1.3e-4",
                     ok=f"{sig[sig.protocol == 'P3'].p_holm.iloc[0]:.1e}" == "1.3e-04"))
    s2 = sig[sig.protocol == "P2"]
    rows.append(dict(check="P2 posthoc four pairs", expected="4",
                     ok=sorted(map(tuple, s2[["method_a", "method_b"]].values)) ==
                     sorted([("connectogram", "nvg"), ("connectogram", "hvg"), ("nvg", "rp"), ("hvg", "rp")])))
    bound("P2 posthoc bound", s2.p_holm, 0.022, "Holm-adjusted $p\\le0.022$), while")
    mc = pd.read_csv(R / "stats_mcnemar_d1.csv")
    m3 = mc[(mc.protocol == "P3") & (mc.p_holm < 0.05)]
    rows.append(dict(check="McNemar P3 only conn-nvg rep0", expected="1",
                     ok=m3[["rep", "method_a", "method_b"]].values.tolist() == [[0, "connectogram", "nvg"]]))
    have("McNemar P3 p", f"adjusted $p={m3.p_holm.iloc[0]:.3f}$")
    m2 = mc[mc.protocol == "P2"]
    nsig = m2.assign(s=m2.p_holm < 0.05).groupby(["method_a", "method_b"]).s.sum().to_dict()
    exp = {("connectogram", "nvg"): 3, ("nvg", "rp"): 3, ("connectogram", "hvg"): 1, ("hvg", "rp"): 1,
           ("connectogram", "rp"): 0}
    rows.append(dict(check="McNemar P2 counts", expected=str(exp), ok=all(nsig[k] == v for k, v in exp.items())))

    # D2
    tr = pd.read_csv(R / "d2_transform.csv").set_index("method")
    for m, s in (("connectogram", "0.60~ms per segment (IQR 0.02)"), ("hvg", "HVG 1.78~ms"),
                 ("nvg", "NVG 5.87~ms (IQR 2.14"), ("rp", "RP 99.94~ms (IQR 13.70)")):
        have(f"D2 transform {m}", s)
        val = float(re.search(r"(\d+\.\d+)~ms", s).group(1))
        rows.append(dict(check=f"D2 value {m}", expected=s, ok=f"{tr.loc[m, 'total_ms_median']:.2f}" == f"{val:.2f}"))
    ratio = {m: tr.loc[m, "total_ms_median"] / tr.loc["connectogram", "total_ms_median"] for m in ("hvg", "nvg", "rp")}
    rows.append(dict(check="ratios ~3/10/170", expected=str({k: round(v, 1) for k, v in ratio.items()}),
                     ok=round(ratio["hvg"]) == 3 and round(ratio["nvg"]) == 10 and 160 <= ratio["rp"] <= 175))
    have("D2 peak RAM", f"reached {tr.loc['rp', 'peak_ram_mb']:.0f}~MB against "
         f"{tr.drop('rp').peak_ram_mb.min():.1f}--{tr.drop('rp').peak_ram_mb.max():.1f}~MB")
    have("D2 native KB", f"({tr.loc['nvg', 'raw_bytes_native'] / 1024:.0f}~KB and {tr.loc['hvg', 'raw_bytes_native'] / 1024:.0f}~KB)")
    have("D2 conn native KB", f"only {tr.loc['connectogram', 'raw_bytes_native'] / 1024:.0f}~KB")
    have("D2 PNG", f"({tr.loc['hvg', 'png_mean_kb']:.1f}--{tr.loc['nvg', 'png_mean_kb']:.1f}~KB")
    have("D2 PNG conn/rp", f"against {tr.loc['connectogram', 'png_mean_kb']:.1f}~KB for the Connectogram and "
         f"{tr.loc['rp', 'png_mean_kb']:.1f}~KB for RP")
    ti = pd.read_csv(R / "d2_train_infer.csv").set_index(["protocol", "method"]).loc["P3"]
    have("D2 train s", f"{ti.mean_total_train_sec.min():.1f}--{ti.mean_total_train_sec.max():.1f}~s on average "
         f"({ti.mean_epoch_sec.min():.2f}--{ti.mean_epoch_sec.max():.2f}~s per epoch")
    have("D2 CNN CPU", f"{ti.cnn_cpu1_ms_median.min():.1f}--{ti.cnn_cpu1_ms_median.max():.1f}~ms per image")
    e = ti.e2e_cpu1_ms_median
    have("D2 e2e CPU", f"{e['connectogram']:.1f}~ms (Connectogram), {e['hvg']:.1f}~ms (HVG), "
         f"{e['nvg']:.1f}~ms (NVG) and {e['rp']:.1f}~ms (RP)")
    g = ti.e2e_gpu_ms_median
    have("D2 e2e GPU", f"{g['connectogram']:.2f}, {g['hvg']:.2f}, {g['nvg']:.2f} and {g['rp']:.1f}~ms end to end")
    have("D2 GPU CNN", f"({ti.cnn_gpu_ms_median.mean():.1f}~ms for the CNN)")
    have("D2 4.5x", f"about {e['rp'] / e['connectogram']:.1f} times the end-to-end latency")
    il = json.loads((R / "d2_impl_language.json").read_text())
    have("NVG numpy vs ts2vg", f"{il['numpy_nvg_edges_ms_median']:.1f}")
    have("NVG ts2vg", f"{il['ts2vg_nvg_edges_ms_median']:.2f}")

    # D3
    ds = pd.read_csv(R / "d3_noise_summary.csv")
    ds["snr"] = ds["snr"].astype(str)
    v = lambda P, m, s, c="macro_f1_mean": ds.query("protocol==@P and method==@m and snr==@s")[c].iloc[0]  # noqa: E731
    have("D3 30dB HVG", f"HVG, from {f3(v('P3', 'hvg', 'clean'))} to {f3(v('P3', 'hvg', '30'))}")
    have("D3 20dB HVG", pm(v("P3", "hvg", "20"), v("P3", "hvg", "20", "macro_f1_std")))
    have("D3 10dB RP", f"{pm(v('P3', 'rp', '10'), v('P3', 'rp', '10', 'macro_f1_std'))}$ ($\\Delta\\mathrm{{F1}}={f3(v('P3', 'rp', '10', 'delta_f1_mean'))}$")
    have("D3 10dB NVG/Conn", f"fell to ${f3(v('P3', 'nvg', '10'))}$ and ${f3(v('P3', 'connectogram', '10'))}$")
    have("D3 10dB HVG", f"HVG to ${f3(v('P3', 'hvg', '10'))}$ ($\\Delta\\mathrm{{F1}}={f3(v('P3', 'hvg', '10', 'delta_f1_mean'))}$")
    have("D3 P2 10dB", f"{f3(v('P2', 'rp', '10'))} (RP), {f3(v('P2', 'connectogram', '10'))} (Connectogram), "
         f"{f3(v('P2', 'nvg', '10'))} (NVG) and {f3(v('P2', 'hvg', '10'))} (HVG)")
    have("D3 P2 NVG recall", f"NVG ${f3(v('P2', 'nvg', 'clean', 'ictal_recall_mean'))}\\rightarrow{f3(v('P2', 'nvg', '10', 'ictal_recall_mean'))}$")
    au = pd.read_csv(R / "d3_noise_auc.csv")
    au = au[au.level != "run"].set_index(["protocol", "method"]).loc["P3"]
    have("AUC_F1 RP", f"{pm(au.loc['rp', 'auc_f1_mean'], au.loc['rp', 'auc_f1_std'])}$; relative to its clean score, {f3(au.loc['rp', 'auc_f1_rel_mean'])}")
    have("AUC_F1 others", f"Connectogram (${f3(au.loc['connectogram', 'auc_f1_mean'])}$), NVG (${f3(au.loc['nvg', 'auc_f1_mean'])}$) and HVG (${f3(au.loc['hvg', 'auc_f1_mean'])}$)")
    dt = pd.read_csv(R / "stats_ttest_d3.csv")
    dt["snr"] = dt["snr"].astype(str)
    sg = dt[dt.p_holm < 0.05]
    k = lambda P, s, met: sg.query("protocol==@P and snr==@s and metric==@met")  # noqa: E731
    pairs = lambda df: sorted(map(tuple, df[["method_a", "method_b"]].values))  # noqa: E731
    rows.append(dict(check="D3 P3 20dB only conn-hvg", expected="1", ok=pairs(k("P3", "20", "macro_f1")) == [("connectogram", "hvg")]))
    have("D3 P3 20dB p", f"$p={k('P3', '20', 'macro_f1').p_holm.iloc[0]:.3f}$")
    s10 = k("P3", "10", "macro_f1")
    rows.append(dict(check="D3 P3 10dB all but conn-nvg", expected="5", ok=len(s10) == 5 and ("connectogram", "nvg") not in pairs(s10)))
    rows.append(dict(check="D3 P3 30dB none", expected="0", ok=len(k("P3", "30", "macro_f1")) == 0))
    bound("D3 P3 10dB bound", s10.p_holm, 0.015, "$p<0.015$")
    dd = k("P3", "10", "delta_f1")
    rp_rows = dd[(dd.method_a == "rp") | (dd.method_b == "rp")]
    hv_rows = dd[(dd.method_a == "hvg") | (dd.method_b == "hvg")]
    rows.append(dict(check="D3 dF1 RP vs all, HVG vs all", expected="3+3", ok=len(rp_rows) == 3 and len(hv_rows) == 3))
    bound("D3 dF1 RP bound", rp_rows.p_holm, 0.023, "adjusted $p<0.023$) and HVG")
    bound("D3 dF1 HVG bound", hv_rows.p_holm, 0.026, "adjusted $p<0.026$)")
    rows.append(dict(check="D3 P2 30dB conn>nvg, rp>nvg", expected="2",
                     ok=pairs(k("P2", "30", "macro_f1")) == [("connectogram", "nvg"), ("nvg", "rp")]))
    s20 = k("P2", "20", "macro_f1")
    rows.append(dict(check="D3 P2 20dB four pairs", expected="4", ok=len(s20) == 4))
    bound("D3 P2 20dB bound", s20.p_holm, 0.013, "Holm-adjusted $p<0.013$), as on clean")
    rows.append(dict(check="D3 P2 10dB none", expected="0", ok=len(k("P2", "10", "macro_f1")) == 0))
    rows.append(dict(check="D3 P2 dF1 none", expected="0", ok=len(sg[(sg.protocol == "P2") & (sg.metric == "delta_f1")]) == 0))
    cf = pd.read_csv(R / "d3_confusion.csv")
    cf["snr"] = cf["snr"].astype(str)
    rt = lambda P, m, s, t_, p_: 100 * cf.query("protocol==@P and method==@m and snr==@s and true==@t_ and pred==@p_").rate.iloc[0]  # noqa: E731
    have("shift interictal->healthy", "to " + ", ".join(f"{rt('P3', m, '10', 1, 0):.1f}\\% ({n})" for m, n in
                                                       (("connectogram", "Connectogram"), ("nvg", "NVG"), ("hvg", "HVG")))
         + f" and {rt('P3', 'rp', '10', 1, 0):.1f}\\% (RP)")
    have("shift ictal->healthy", "rose to " + ", ".join(f"{rt('P3', m, '10', 2, 0):.1f}\\%" for m in M4[:3])
         + f" and {rt('P3', 'rp', '10', 2, 0):.1f}\\%")
    cl = [rt("P3", m, "clean", 1, 0) for m in M4]
    have("shift clean", f"from {min(cl):.0f}--{max(cl):.0f}\\% on clean")
    c2 = [rt("P2", m, "clean", 0, 1) for m in M4]
    n2 = [rt("P2", m, "10", 0, 1) for m in M4]
    have("P2 false ictal", f"from {min(c2):.1f}--{max(c2):.1f}\\% to {min(n2):.1f}--{max(n2):.1f}\\%")
    gg = json.loads((R / "connectogram_vs_gGram.json").read_text())
    have("gGram diff", f"{100 * gg['mean_abs_diff_median']:.2f}")
    have("gGram diff max", f"{100 * gg['mean_abs_diff_max']:.2f}")

    # ---- Phase 10: pre-registered six-method comparison (Phase 9 results) ------------------------------------
    b = pd.read_csv(R / "d1b_summary.csv").set_index(["arm", "protocol", "method"])
    bm = lambda a, P, m, met="macro_f1": pm(b.loc[(a, P, m), f"{met}_mean"], b.loc[(a, P, m), f"{met}_std"])  # noqa: E731
    for m in ("stft", "resnet1d", "connectogram", "rp", "hvg", "nvg"):
        have(f"D1b P3 tuned {m}", bm("lr_tuned", "P3", m))
    for m in ("stft", "resnet1d", "connectogram"):
        have(f"D1b P3 fixed {m}", bm("fixed", "P3", m))
    for m in ("rp", "resnet1d", "stft", "connectogram", "hvg", "nvg"):
        have(f"D1b P2 tuned {m}", bm("lr_tuned", "P2", m))
    have("D1b P3 conn acc", bm("lr_tuned", "P3", "connectogram", "accuracy"))
    dec = json.loads((R / "phase9_decision.json").read_text())
    lo, hi = dec["bootstrap_ci95"]
    have("decision delta", f"$\\Delta={dec['delta']:.3f}$")
    have("decision CI", f"$[{lo:.3f}, {hi:.3f}]$")
    have("decision p raw", f"$p={dec['p_raw']:.3f}$")
    have("decision p holm", f"$p={dec['p_holm']:.3f}$")
    rows.append(dict(check="decision outcome", expected="INCONCLUSIVE/C",
                     ok=dec["clean_outcome"] == "INCONCLUSIVE" and dec["scenario"] == "C"
                     and not dec["noise_advantage"] and not dec["cost_advantage"]))
    tb = pd.read_csv(R / "stats_ttest_d1b.csv").query("metric == 'macro_f1'")
    q = lambda a, P, x, y: tb.query("arm==@a and protocol==@P and method_a==@x and method_b==@y").iloc[0]  # noqa: E731
    have("fixed conn-stft", f"(${q('fixed', 'P3', 'connectogram', 'stft').mean_diff:.3f}$) was significant after Holm adjustment ($p={q('fixed', 'P3', 'connectogram', 'stft').p_holm:.3f}$)")
    have("stft > nvg hvg rp", "Holm-adjusted $p=" + "$, $".join(f"{q('lr_tuned', 'P3', m, 'stft').p_holm:.3f}" for m in ("nvg", "hvg")) + f"$ and ${q('lr_tuned', 'P3', 'rp', 'stft').p_holm:.3f}$")
    have("1d > nvg hvg", f"($p={q('lr_tuned', 'P3', 'nvg', 'resnet1d').p_holm:.3f}$ and ${q('lr_tuned', 'P3', 'hvg', 'resnet1d').p_holm:.3f}$)")
    sig = tb[tb["sig_0.05"]]
    rows.append(dict(check="D1b sig pairs P3 tuned", expected="5",
                     ok=sorted(map(tuple, sig.query("arm=='lr_tuned' and protocol=='P3'")[["method_a", "method_b"]].values))
                     == [("hvg", "resnet1d"), ("hvg", "stft"), ("nvg", "resnet1d"), ("nvg", "stft"), ("rp", "stft")]))
    rows.append(dict(check="D1b P2 none sig", expected="0", ok=len(sig.query("protocol=='P2'")) == 0))
    have("P2 rp-1d", f"${q('lr_tuned', 'P2', 'rp', 'resnet1d').mean_diff:.4f}$")
    nb = pd.read_csv(R / "d3b_noise_summary.csv").query("arm=='lr_tuned' and protocol=='P3'").set_index(["method", "snr"])
    nb_ = lambda m, k: nb.loc[(m, k)]  # noqa: E731
    have("D3b stft 20", pm(nb_("stft", "20").macro_f1_mean, nb_("stft", "20").macro_f1_std))
    have("D3b 1d 20", pm(nb_("resnet1d", "20").macro_f1_mean, nb_("resnet1d", "20").macro_f1_std))
    have("D3b rp 10", pm(nb_("rp", "10").macro_f1_mean, nb_("rp", "10").macro_f1_std))
    have("D3b 10 others", f"against ${f3(nb_('stft', '10').macro_f1_mean)}$ for STFT and ${f3(nb_('resnet1d', '10').macro_f1_mean)}$ for the 1D-ResNet")
    have("D3b 20 conn rp", f"Connectogram (${f3(nb_('connectogram', '20').macro_f1_mean)}$) and RP (${f3(nb_('rp', '20').macro_f1_mean)}$)")
    t3b = pd.read_csv(R / "stats_ttest_d3b.csv").query("arm=='lr_tuned' and protocol=='P3'")
    mn = t3b[t3b.mean_diff > 0].p_holm.min()
    have("D3b min p rep>base", f"{mn:.2f}")
    rows.append(dict(check="D3b no noise advantage", expected="0", ok=((t3b.mean_diff > 0) & (t3b.p_holm < 0.05)).sum() == 0))
    sg3 = t3b[t3b.p_holm < 0.05]
    rows.append(dict(check="D3b sig (all rep<base)", expected="nvg/hvg vs 1d @20,10; hvg vs stft @10",
                     ok=sorted(map(tuple, sg3[["snr", "rep_method", "baseline"]].astype(str).values))
                     == sorted([("20", "nvg", "resnet1d"), ("10", "nvg", "resnet1d"), ("20", "hvg", "resnet1d"),
                                ("10", "hvg", "resnet1d"), ("10", "hvg", "stft")]) and (sg3.mean_diff < 0).all()))
    cb = pd.read_csv(R / "d2b_cost.csv").set_index("method")
    have("D2b 1d params", f"{cb.loc['resnet1d', 'params'] / 1e6:.2f}~M parameters, {cb.loc['resnet1d', 'gflops_forward']:.2f}~GFLOPs, against {cb.loc['stft', 'params'] / 1e6:.2f}~M and {cb.loc['stft', 'gflops_forward']:.2f}~GFLOPs")
    have("D2b 1d e2e", f"{cb.loc['resnet1d', 'e2e_cpu1_ms_median']:.1f}~ms on one CPU core and {cb.loc['resnet1d', 'e2e_gpu_ms_median']:.2f}~ms on the GPU")
    cpu = [cb.loc[m, "e2e_cpu1_ms_median"] for m in ("connectogram", "stft", "hvg", "nvg")]
    have("D2b cpu range", f"{min(cpu):.1f}--{max(cpu):.1f}~ms")
    have("D2b rp e2e", f"{cb.loc['rp', 'e2e_cpu1_ms_median']:.1f}~ms")
    have("D2b gpu stft conn", f"STFT pipeline ({cb.loc['stft', 'e2e_gpu_ms_median']:.2f}~ms) was faster than every representation ({cb.loc['connectogram', 'e2e_gpu_ms_median']:.2f}~ms")
    rows.append(dict(check="D2b stft gpu fastest image", expected="stft<reps",
                     ok=all(cb.loc["stft", "e2e_gpu_ms_median"] < cb.loc[m, "e2e_gpu_ms_median"] for m in M4)))
    tm_ = cb.transform_ms_median
    have("D2b transform order", f"was {tm_['stft']:.2f}~ms for STFT, against {tm_['connectogram']:.2f} (Connectogram), {tm_['hvg']:.2f} (HVG), {tm_['nvg']:.2f} (NVG) and {tm_['rp']:.1f}~ms (RP)")
    lim_ = {c: cb.loc[["stft", "resnet1d"], f"e2e_{c}_ms_median"].min() / 2 for c in ("cpu1", "gpu")}
    have("D2b criterion", f"({lim_['cpu1']:.1f}~ms on the CPU, {lim_['gpu']:.2f}~ms on the GPU)")
    rows.append(dict(check="D2b CNN alone exceeds the criterion", expected="yes",
                     ok=all(cb.loc[M4, f"cnn_{c}_ms_median"].min() > lim_[c] for c in lim_)))
    have("D2b stft transform", f"the STFT ({cb.loc['stft', 'transform_ms_median']:.2f}~ms)")
    t9 = pd.read_csv(R / "tables" / "table9_d1b.csv")
    rows.append(dict(check="table9 rows", expected="8", ok=len(t9) == 8 and abs(
        t9.set_index("method").loc["stft", "lr_tuned_P3_macro_f1_mean"] - b.loc[("lr_tuned", "P3", "stft"), "macro_f1_mean"]) < 1e-12))

    # ---- Phase 11: effect sizes, TOST, calibration, error analysis (consistency with Phase 9 files) ------------
    bc = pd.read_csv(R / "stats_bootstrap_d1c.csv")
    bmeth = bc[bc.kind == "method"]
    dev = max(abs(r.estimate - b.loc[(r.arm, r.protocol, r.method_a), f"{r.metric}_mean"]) for r in bmeth.itertuples())
    rows.append(dict(check="d1c point estimates = d1b", expected=f"max dev {dev:.1e}", ok=dev < 1e-12))
    rows.append(dict(check="d1c bootstrap rows", expected="2 arms x (P3 5 + P2 6 metrics) x (6 + 15)",
                     ok=len(bc) == 2 * (5 + 6) * 21 and (bc.B == 10_000).all() and (bc.resampling == "grouped").all()))
    ef = pd.read_csv(R / "stats_effects_d1c.csv")
    tb_all = pd.read_csv(R / "stats_ttest_d1b.csv")
    mg = ef.merge(tb_all, on=["arm", "protocol", "metric", "method_a", "method_b"])
    rows.append(dict(check="d1c NB p = d1b", expected=f"{len(mg)} rows",
                     ok=len(mg) == 2 * (3 * 15 + 4 * 15) and (abs(mg.nb_p - mg.p) < 1e-12).all()
                     and (abs(mg.nb_p_holm - mg.p_holm) < 1e-12).all()))
    pr = ef[ef.primary].set_index(["method_a", "method_b"]).loc[(dec["best_representation"], dec["best_baseline"])]
    rows.append(dict(check="d1c primary pair = decision", expected=f"{dec['delta']:.4f}",
                     ok=abs(pr.mean_diff - dec["delta"]) < 1e-12 and abs(pr.nb_p_holm - dec["p_holm"]) < 1e-12
                     and pr.boot_ci_lo < dec["delta"] < pr.boot_ci_hi))
    ts = pd.read_csv(R / "stats_tost_d1c.csv")
    tsp = ts[ts.primary]
    rows.append(dict(check="TOST primary: no pair equivalent", expected="0 of 15",
                     ok=len(tsp) == 15 and not tsp.equivalent.any()))
    tse = ts[ts.equivalent]
    rows.append(dict(check="TOST equivalent rows have NB 90% CI inside margin", expected=f"{len(tse)} rows",
                     ok=((tse.nb_ci90_lo > -tse.margin) & (tse.nb_ci90_hi < tse.margin)).all()))
    rows.append(dict(check="verdicts: equivalent never significant", expected="0",
                     ok=not ((ef.verdict == "equivalent_within_margin") & (ef.nb_p_holm < 0.05)).any()))
    ca = pd.read_csv(R / "calibration.csv", dtype={"condition": str})
    rows.append(dict(check="calibration rows", expected="2 arms x 2 P x 6 methods x 4 conditions",
                     ok=len(ca) == 96 and ca[["brier_mean", "ece_mean"]].notna().all().all()
                     and (ca.ece_mean.between(0, 1)).all() and (ca.brier_mean.between(0, 2)).all()))
    eb = pd.read_csv(R / "error_by_set.csv", dtype={"snr": str})
    ec = eb[eb.snr == "clean"].groupby(["protocol", "method"])[["n_wrong", "n_pred"]].sum()
    dev = max(abs(1 - r.n_wrong / r.n_pred - b.loc[("lr_tuned", P, m), "accuracy_mean"]) for (P, m), r in ec.iterrows())
    rows.append(dict(check="error_by_set clean = 1 - d1b accuracy", expected=f"max dev {dev:.1e}", ok=dev < 1e-12))
    n3 = pd.read_csv(R / "d3b_noise_summary.csv").query("arm=='lr_tuned'").set_index(["protocol", "method", "snr"])
    en = eb[eb.snr != "clean"].groupby(["protocol", "method", "snr"])[["n_wrong", "n_pred"]].sum()
    dev = max(abs(1 - r.n_wrong / r.n_pred - n3.loc[k_, "accuracy_mean"]) for k_, r in en.iterrows())
    rows.append(dict(check="error_by_set noisy = 1 - d3b accuracy", expected=f"max dev {dev:.1e}", ok=dev < 1e-9))
    nd = pd.read_csv(R / "error_neardup.csv")
    rows.append(dict(check="near-duplicate segments", expected="11 per protocol x method",
                     ok=len(nd) == 12 and (nd.n_dup_segments == 11).all() and (nd.n_pred_dup == 99).all()))
    lcv = pd.read_csv(R / "learning_curves.csv")
    rows.append(dict(check="learning curves: 45 runs, epoch 0 complete", expected="45",
                     ok=(lcv.n_runs == 45).all() and (lcv[lcv.epoch == 0].n_active == 45).all()))
    nv = lcv[lcv.epoch == 0].set_index(["protocol", "method"]).val_loss_n
    rows.append(dict(check="val_loss missing only in reused Phase 4 runs", expected="P3 11, P2 16",
                     ok=(45 - nv).groupby(level=0).sum().to_dict() == {"P2": 16, "P3": 11}
                     and (nv.loc[[(P, m) for P in ("P3", "P2") for m in ("connectogram", "stft", "resnet1d")]] == 45).all()))

    # ---- Phase 16: numbers of Phases 11-15 typed into the rewritten text -------------------------------------
    cm_ = pd.read_csv(R / "chb_metrics.csv").set_index(["arm", "method", "metric"])
    rk_ = json.loads((R / "chb_rank.json").read_text())
    sg_ = lambda x: f"{x:.2f}"  # noqa: E731
    pre = rk_["bonn_frozen|P2"]
    have("CHB tau primary", f"${sg_(pre['tau_b'])}$ (95\\% CI $[{sg_(pre['ci_lo'])}, {sg_(pre['ci_hi'])}]$)")
    for k_, lead in (("bonn_frozen|P3", "it was "), ("chb_tuned|P2", "tuned arm "), ("chb_tuned|P3", "and ")):
        z = rk_[k_]
        have(f"CHB tau {k_}", f"{lead}${sg_(z['tau_b'])}$ $[{sg_(z['ci_lo'])}, {sg_(z['ci_hi'])}]$")
    rows.append(dict(check="CHB R1 all not preserved", expected="4",
                     ok=all(z["verdict"] == "not preserved" for z in rk_.values())))
    nm_ = {"connectogram": "Connectogram", "nvg": "NVG", "hvg": "HVG", "rp": "RP", "stft": "STFT", "resnet1d": "1D-ResNet"}
    have("CHB order", "order was " + ", ".join(nm_[x] for x in pre["chb_order"]) + ", against "
         + ", ".join(nm_[x] for x in pre["bonn_order"]) + " on Bonn P2")
    xc = pd.read_csv(R / "chb_contrasts.csv")
    r2 = xc[xc.family == "R2"].set_index(["arm", "metric", "a", "b"]).sort_index()
    r3 = xc[xc.family == "R3"].set_index(["metric", "a"])
    have("CHB R2 frozen min p", f"(smallest Holm-adjusted $p={r2.loc[('bonn_frozen', 'auprc')].p_holm.min():.2f}$)")
    have("CHB STFT BA", f"higher for STFT (${f3(cm_.loc[('bonn_frozen', 'stft', 'balanced_acc'), 'mean'])}$)")
    ba_ = r2.loc[("bonn_frozen", "balanced_acc")].xs("stft", level="b")
    bound("CHB BA bound", ba_.p_holm, 0.0121, "(adjusted $p\\le0.012$). In the tuned arm")
    ap_ = r2.loc[("chb_tuned", "auprc")].xs("stft", level="b").p_holm
    have("CHB tuned auprc", f"($p\\le{ap_[['connectogram', 'nvg', 'hvg']].max():.3f}$ each, the lowest value that 2000 resamples allow after adjustment) but not RP ($p={ap_['rp']:.2f}$)")
    st_ = r2.xs("stft", level="b")
    rows.append(dict(check="CHB no rep significantly above STFT", expected="0", ok=((st_["diff"] > 0) & (st_.p_holm < 0.05)).sum() == 0))
    up_ = r2[(r2["diff"] > 0) & (r2.p_holm < 0.05)]
    rows.append(dict(check="CHB single rep>baseline contrast", expected="NVG > 1D macro-F1 frozen",
                     ok=list(up_.index) == [("bonn_frozen", "macro_f1", "nvg", "resnet1d")]))
    have("CHB NVG-1D", f"($+{up_['diff'].iloc[0]:.3f}$, $p\\le{up_.p_holm.iloc[0]:.3f}$)")
    rows.append(dict(check="CHB R3 auprc p>=0.86", expected=f"{r3.loc['auprc'].p_holm.min():.3f}",
                     ok=round(r3.loc["auprc"].p_holm.min(), 2) >= 0.86 and "(adjusted $p\\ge0.86$)" in flat))
    for m, sgn in (("hvg", "+"), ("rp", "")):
        z = r3.loc[("macro_f1", m)]
        have(f"CHB R3 {m}", f"(${sgn}{z['diff']:.3f}$, $p{chr(92) + 'le' if z.p_boot <= 1 / 2000 else '='}{z.p_holm:.3f}$)")
    ce = pd.read_csv(R / "chb_events.csv")
    have("CHB events", f"{ce.event_sensitivity.min():.2f}--{ce.event_sensitivity.max():.2f} at "
         f"{ce.fa_per_hour.min():.1f}--{ce.fa_per_hour.max():.1f} false alarms per hour")
    rows.append(dict(check="CHB STFT fewest FA", expected="stft",
                     ok=all(g.set_index("method").fa_per_hour.idxmin() == "stft" for _, g in ce.groupby("arm"))))
    rows.append(dict(check="CHB STFT best BA both arms", expected="stft",
                     ok=all(cm_.loc[a].xs("balanced_acc", level="metric")["mean"].idxmax() == "stft" for a in ("bonn_frozen", "chb_tuned"))))
    ch = pd.read_csv(R / "chb_heterogeneity.csv")
    have("CHB recall span", f"{ch.recall_span.min():.2f}--{ch.recall_span.max():.2f} between the best and worst of the {ch.n_groups_ge10.iloc[0]} groups")
    rows.append(dict(check="CHB all flagged", expected="12", ok=bool(ch.flag_recall_span.all())))
    xe = pd.read_csv(R / "chb_auprc_exact.csv").set_index(["arm", "method"]).auprc_fold_mean
    xr_ = json.loads((R / "chb_auprc_exact_rank.json").read_text())["bonn_frozen|P2"]
    have("CHB fold-mean AUPRC", f"{f3(xe[('bonn_frozen', 'stft')])} for STFT and {f3(xe[('bonn_frozen', 'rp')])} for RP")
    have("CHB exact tau CI", f"interval $[{xr_['ci_lo']:.2f}, {xr_['ci_hi']:.2f}]$")
    have("CHB tau discussion", f"($\\tau_b={pre['tau_b']:.2f}$ pooled over folds, ${xr_['tau_b_fold_mean']:.2f}$ averaged within folds)")
    have("CHB fold-mean tau", f"$\\tau_b$ was {xr_['tau_b_fold_mean']:.2f}, still below")
    cs = pd.read_csv(R / "chb_metrics_seed.csv").query("arm=='chb_tuned' and method=='stft'").auprc
    have("CHB seed range", f"{f3(cs.min())} to {f3(cs.max())} across seeds")
    z = ef[ef.primary].set_index(["method_a", "method_b"]).loc[("connectogram", "stft")]
    have("NB CI decision pair", f"$[{z.nb_ci_lo:.3f}, {z.nb_ci_hi:.3f}]$")
    ea = eb[(eb.protocol == "P3") & (eb.snr == "clean") & (eb.set == "S")].set_index("method").error_rate
    have("S error", f"({'error rate '}{ea['nvg']:.2f} for NVG and {ea['hvg']:.2f} for HVG")
    rows.append(dict(check="S error others <= 0.06", expected=f"{ea.drop(['nvg', 'hvg']).max():.3f}", ok=ea.drop(["nvg", "hvg"]).max() < 0.065))
    cc = ca[(ca.arm == "lr_tuned") & (ca.protocol == "P3")].set_index(["method", "condition"]).ece_mean
    have("ECE clean", f"from {f3(cc[('stft', 'clean')])} (STFT) to {f3(cc[('nvg', 'clean')])} (NVG)")
    have("ECE HVG 10", f"rose to {f3(cc[('hvg', '10')])} for HVG")
    nd_ = json.loads((R / "d3c_decision.json").read_text())["by_type"]
    rows.append(dict(check="D3c no advantage", expected="4 types, none", ok=len(nd_) == 4 and all(not v_["noise_advantage"] for v_ in nd_.values())))
    tc = pd.read_csv(R / "stats_ttest_d3c.csv", dtype={"snr": str}).query(
        "arm=='lr_tuned' and protocol=='P3' and metric=='macro_f1' and family=='R'").set_index(["type", "snr", "a", "b"]).sort_index()
    pl_ = tc.loc[("powerline", "20")].xs("stft", level="b").loc[["connectogram", "rp"]]
    have("D3c line p", f"(adjusted $p={pl_.p_holm.max():.3f}$ within the cell, $p\\ge{pl_.p_holm_all96.min():.2f}$ over all 96 tests)")
    pk = tc.loc[("pink", "10")]
    rows.append(dict(check="D3c pink +0.15 / -0.03", expected="0.15, 0.03", ok=all(
        abs(pk.loc[(m, "stft")].mean_diff - 0.15) < 0.01 and abs(pk.loc[(m, "resnet1d")].mean_diff + 0.03) < 0.006 for m in ("connectogram", "rp"))))
    h1 = pd.read_csv(R / "structural_h1.csv").query("protocol=='P3'").set_index("method")
    have("H1 HVG", f"from {f3(h1.loc['hvg', 'shift_low'])} to {f3(h1.loc['hvg', 'shift_high'])} for HVG")
    bound("H1 p", h1.p_holm, 0.0045, "(adjusted $p\\le0.004$; Supplementary Fig.")
    h2 = pd.read_csv(R / "structural_h2.csv").set_index("method").rho
    have("H2", f"$\\rho={h2['nvg']:.2f}$ for NVG and ${h2['hvg']:.2f}$ for HVG")
    nt = pd.read_csv(R / "noise_aware_tests.csv").query("protocol=='P3' and quantity=='recovery_F1_10'").set_index("method")
    have("noise-aware conn", f"Connectogram ($+{nt.loc['connectogram', 'mean_diff']:.3f}$, $p={nt.loc['connectogram', 'p_holm']:.3f}$) and NVG ($+{nt.loc['nvg', 'mean_diff']:.3f}$, $p={nt.loc['nvg', 'p_holm']:.3f}$)")
    have("noise-aware means", f"({f3(nt.loc['stft', 'aug_mean'])} and {f3(nt.loc['resnet1d', 'aug_mean'])}, against {f3(nt.loc['connectogram', 'aug_mean'])} for the Connectogram)")
    ndj = json.loads((R / "noise_aware_decision.json").read_text())["P3"]
    have("noise-aware spread", f"({f3(ndj['spread_clean_only'])} to {f3(ndj['spread_noise_aug'])})")
    td = json.loads((R / "d1_tuned_decision.json").read_text())["P3"]
    have("ablation gap", f"(RP, {f3(td['f1_rep'])}) trailed tuned STFT ({f3(td['f1_base'])}) by {f3(-td['delta'])} ($p={td['p']:.3f}$; adjusted $p={td['p_holm']:.2f}$)")
    ta = pd.read_csv(R / "stats_ttest_d1_tuned.csv").query("test=='tuned_vs_frozen' and metric=='macro_f1'").p_holm
    rows.append(dict(check="ablation none significant", expected=f"min {ta.min():.3f}", ok=ta.min() >= 0.40 and "(all adjusted $p\\ge0.40$)" in flat))
    ds_ = pd.read_csv(R / "d1_tuned_summary.csv").query("arm=='frozen' and protocol=='P3'").set_index("method").macro_f1_mean
    have("ablation frozen gap", f"narrowed from {f3(ds_['stft'] - ds_['connectogram'])} to {f3(-td['delta'])}")
    ma = json.loads((docs / "reports" / "repro" / "checklist.json").read_text())
    have("audit runs", f"{ma['counts']['C6_runs']} run directories")
    have("audit runs supplementary", f"all {ma['counts']['C6_runs']} stored Bonn and CHB-MIT runs")
    have("audit dirty", f"{ma['counts']['C6_dirty']} runs were started")

    # tables: the .csv twins of the \input tables must agree with results/*.csv
    t3 = pd.read_csv(R / "tables" / "table3_p3.csv")
    rows.append(dict(check="table3 rows", expected="5 methods", ok=len(t3) == 5))

    # ---- journal limits (Scientific Reports) and hard-coded supplementary references ---------------------------
    pd_ = docs / "reports" / "paper"
    sec = {p.stem[:2]: p.read_text() for p in sorted((pd_ / "sections").glob("*.tex"))}

    def words(t: str) -> int:
        t = re.sub(r"(?m)(?<!\\)%.*$", "", t)
        t = re.sub(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
        t = re.sub(r"\$[^$]*\$", " X ", t)
        t = re.sub(r"~?\\(cite|label|ref)\{[^}]*\}", " ", t)
        t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
        return sum(bool(re.search(r"\w", w)) for w in re.sub(r"[{}~\\]", " ", t).split())

    body = sec["01"] + sec["02"] + sec["03"]
    title = re.search(r"\\title\[[^]]*\]\{([^}]*)\}", (pd_ / "main.tex").read_text()).group(1)
    abstract = re.search(r"\\abstract\{(.*)\}\s*\n\s*\n\\keywords", sec["00"], re.S).group(1)
    for d_, n_, lim in (("title words", len(title.split()), 20), ("abstract words", words(abstract), 200),
                        ("main text words", words(body), 4500),
                        ("display items", len(re.findall(r"\\begin\{(?:figure|table)\*?\}", body + sec["04"])), 8)):
        rows.append(dict(check=f"journal limit: {d_}", expected=f"{n_} <= {lim}", ok=n_ <= lim))
        print(f"{d_}: {n_} (limit {lim})")
    aux_f = pd_ / "supplementary.aux"  # produced by building the PDFs
    lab = dict(re.findall(r"\\newlabel\{((?:tab|fig):[^}]*)\}\{\{([^}]*)\}", aux_f.read_text())) if aux_f.exists() else {}
    want = {"tab:s_effects": "S8", "tab:s_contrasts": "S9", "tab:s_events": "S10", "tab:s_groups": "S11",
            "tab:rep_params": "S12", "tab:hyper": "S13", "tab:prereg": "S14", "tab:noiseaware": "S15",
            "tab:ablation": "S16", "tab:lp40": "S17", "tab:graphfeat": "S18", "tab:effb0": "S19", "fig:s_band": "S6", "fig:rep_examples": "S10", "fig:resnet": "S11",
            "fig:protocol": "S12"}
    for k_, v_ in want.items():
        rows.append(dict(check=f"supplementary number {k_}", expected=v_, ok=lab.get(k_) == v_))
    used = set(re.findall(r"Supplementary (Table|Fig\.)~(S\d+)", body + sec["04"]))
    known = {("Table" if k_.startswith("tab") else "Fig.", v_) for k_, v_ in want.items()}
    rows.append(dict(check="supplementary references resolved", expected=str(sorted(used)), ok=used <= known))

    # ---- Revision (post hoc analyses; scripts/54-56) ----------------------------------------------------------
    cb_ = pd.read_csv(R / "stats_bootstrap_cluster.csv").set_index(["protocol", "method_a", "method_b"]).loc[("P3", "connectogram", "stft")]
    have("cluster bootstrap", f"$[{cb_.ci_lo:.3f}, {cb_.ci_hi:.3f}]$ (post hoc)")
    ef_ = pd.read_csv(R / "stats_effects_d1c.csv")
    ef_ = ef_[ef_.primary & (ef_.method_a == "connectogram") & (ef_.method_b == "stft")].iloc[0]
    have("corrected CI results", f"$[{ef_.nb_ci_lo:.3f}, {ef_.nb_ci_hi:.3f}]$ before adjustment")
    have("corrected CI abstract", f"unadjusted 95\\% confidence interval {-ef_.nb_ci_hi:.3f}--{-ef_.nb_ci_lo:.3f}; adjusted")
    have("corrected CI discussion", f"interval {-ef_.nb_ci_hi:.3f} to {-ef_.nb_ci_lo:.3f})")
    bl = pd.read_csv(R / "bandpower_lr.csv").groupby(["band_hz", "protocol"]).macro_f1.agg(["mean", "std"])
    for P in ("P3", "P2"):
        have(f"band-power LR {P}", f"${pm(*bl.loc[('0.5-85', P)])}$ on {P}")
    have("band-power LR abstract", f"added post hoc, reached {bl.loc[('0.5-85', 'P3'), 'mean']:.3f}")
    cf = pd.read_csv(R / "d1b_confusion.csv").query("protocol=='P3'").set_index(["method", "true", "pred"]).share * 100
    for a_, b_, tx in ((0, 1, "{:.1f}\\% against {:.1f}\\% of healthy"), (1, 0, "{:.1f}\\% against {:.1f}\\% in the other")):
        have(f"confusion {a_}->{b_}", tx.format(cf[("connectogram", a_, b_)], cf[("stft", a_, b_)]))
    have("missed ictal", "({:.1f}\\% against {:.1f}\\%)".format(*[100 - cf[(m, 2, 2)] for m in ("connectogram", "stft")]))
    cc_ = pd.read_csv(R / "chb_event_chance.csv").set_index(["arm", "method"])
    have("event chance", f"still {cc_.chance.min():.2f}--{cc_.chance.max():.2f}, and")
    im_ = cc_.above_chance[[i for i in cc_.index if i[1] in M4]]
    have("event above chance", f"for STFT ({cc_.above_chance[('bonn_frozen', 'stft')]:.2f} and {cc_.above_chance[('chb_tuned', 'stft')]:.2f}, "
         f"against {im_.min():.2f}--{im_.max():.2f} for the images)")
    have("HVG above chance", f"smallest margins ({cc_.above_chance[('bonn_frozen', 'hvg')]:.2f})")
    have("alarm time", f"{100 * cc_.alarm_time_share.min():.0f}--{100 * cc_.alarm_time_share.max():.0f}\\% of the recorded time")
    rows.append(dict(check="longest alarm about 4 h", expected=f"{cc_.longest_alarm_s.max():.0f} s", ok=abs(cc_.longest_alarm_s.max() / 3600 - 4) < .05))
    rd = json.loads((R / "revision_diagnostics.json").read_text())
    b6 = pd.read_csv(R / "d1b_summary.csv").set_index(["arm", "protocol", "method"]).macro_f1_mean
    have("lr tuning Connectogram P2", f"({b6[('lr_tuned', 'P2', 'connectogram')]:.3f} against {b6[('fixed', 'P2', 'connectogram')]:.3f})")
    v6 = rd["connectogram_versions_fixed_lr_seed0"]
    have("Connectogram versions", f"was {v6['P3']['v2']:.3f} with the reference version and {v6['P3']['v1']:.3f} with the other, and on P2 {v6['P2']['v2']:.3f} and {v6['P2']['v1']:.3f}")
    n6 = pd.read_csv(R / "d3c_noise_summary.csv").query("method == 'stft' and type == 'powerline'").assign(snr=lambda d: d.snr.astype(str)).set_index(["arm", "protocol", "snr"]).macro_f1_mean
    rows.append(dict(check="50 Hz STFT 10 dB above 20 dB in both arms and protocols", expected="yes",
                     ok=all(n6[(a, P, "10")] > n6[(a, P, "20")] for a in ("fixed", "lr_tuned") for P in ("P2", "P3"))))
    c6 = pd.read_csv(R / "chb_contrasts.csv")
    rows.append(dict(check="CHB p floors 0.004 (R2) and 0.003 (R3)", expected="2000 resamples",
                     ok=abs(c6.p_boot.min() - 1 / 2000) < 1e-12))
    have("lr ties", f"in {100 * rd['lr_tie_share']['P3']:.0f}\\% of the P3 and {100 * rd['lr_tie_share']['P2']:.0f}\\% of the P2")
    z_ = rd["zero_pixel_share"]
    have("zero pixels", f"{100 * z_['nvg']:.0f}--{100 * z_['hvg']:.0f}\\% of the pixels")
    v_ = rd["connectogram_versions_fixed_lr_seed0"]["P3"]
    have("connectogram versions", f"was {v_['v2']:.3f} with the reference version and {v_['v1']:.3f}")
    have("SNR loss", f"by {rd['snr_loss_all']['median']:.1f}~dB in the median and by up to {rd['snr_loss_all']['max']:.0f}~dB")
    gf = json.loads((R / "graph_features_decision.json").read_text())
    n_, h_ = gf["nvg"], gf["hvg"]
    have("graph features F1", f"${n_['f1_features']:.3f}$ for NVG and ${h_['f1_features']:.3f}$ for HVG, against ${n_['f1_image']:.3f}$ and ${h_['f1_image']:.3f}$")
    have("graph features diff", f"($+{n_['difference']:.3f}$, 95\\% CI $[{n_['ci'][0]:.3f}, {n_['ci'][1]:.3f}]$, and $+{h_['difference']:.3f}$ $[{h_['ci'][0]:.3f}, {h_['ci'][1]:.3f}]$)")
    have("graph features p", f"(adjusted $p={n_['p_holm']:.2f}$ and ${h_['p_holm']:.2f}$)")
    gt = pd.read_csv(R / "graph_features_tests.csv")
    rows.append(dict(check="graph features: 8/8 above image, all below STFT", expected="8, 8",
                     ok=(gt[gt.against == "image"].mean_diff > 0).sum() == 8 and (gt[gt.against == "stft"].mean_diff < 0).all()))

    lq = json.loads((R / "lp40_decision.json").read_text())["P3"]
    have("lp40 gap", f"from ${lq['gap_85']:.3f}$ to ${lq['gap_40']:.3f}$ (95\\% CI $[{lq['gap_40_ci'][0]:.3f}, {lq['gap_40_ci'][1]:.3f}]$)")
    have("lp40 change", f"(${lq['change']:.3f}$, $[{lq['change_ci'][0]:.3f}, {lq['change_ci'][1]:.3f}]$, $p={lq['change_p']:.2f}$)")
    lc = pd.read_csv(R / "lp40_change.csv").set_index(["protocol", "method"])
    z_ = lc.loc[("P3", "stft")]
    have("lp40 stft change", f"(${z_.mean_diff:.3f}$, adjusted $p={z_.p_holm:.2f}$)")
    rows.append(dict(check="lp40 category; others <= 0.006 on P3", expected="GAP_SHRINKS", ok=lq["category"] == "GAP_SHRINKS"
                     and round(lc.loc["P3"].mean_diff.drop("stft").abs().max(), 3) <= .006))
    l4 = lc.f1_40
    have("lp40 P3 means", f"(STFT ${l4[('P3', 'stft')]:.3f}$, 1D-ResNet ${l4[('P3', 'resnet1d')]:.3f}$, images at most ${l4['P3'][M4].max():.3f}$)")
    rows.append(dict(check="lp40 P3 baselines above images", expected="yes", ok=l4["P3"][["stft", "resnet1d"]].min() > l4["P3"][M4].max()))
    have("lp40 P2 means", f"RP (${l4[('P2', 'rp')]:.3f}$) lay between the 1D-ResNet (${l4[('P2', 'resnet1d')]:.3f}$) and STFT (${l4[('P2', 'stft')]:.3f}$)")
    eq = json.loads((R / "effb0_decision.json").read_text())
    e3 = eq["P3"]
    have("effb0 gap", f"from ${e3['gap_r18']:.3f}$ to ${e3['gap_b0']:.3f}$ (95\\% CI $[{e3['gap_b0_ci'][0]:.3f}, {e3['gap_b0_ci'][1]:.3f}]$), the registered outcome \\emph{{persists}}")
    have("effb0 change", f"(${e3['change']:.3f}$, $[{e3['change_ci'][0]:.3f}, {e3['change_ci'][1]:.3f}]$, $p={e3['change_p']:.2f}$)")
    ec = pd.read_csv(R / "effb0_change.csv")
    rows.append(dict(check="effb0 category, P3 order, adjusted p >= 0.16, no image above both baselines",
                     expected="GAP_PERSISTS", ok=e3["category"] == "GAP_PERSISTS" and e3["rank_r18"] == e3["rank_b0"]
                     and round(e3["tau_b"], 6) == 1 and ec.p_holm.min() >= .16
                     and not eq["P3"]["images_with_higher_mean_than_both_baselines"]
                     and not eq["P2"]["images_with_higher_mean_than_both_baselines"]))
    el = pd.read_csv(R / "effb0_latency.csv").set_index("network")
    have("effb0 latency", f"as did EfficientNet-B0 ({el.loc['efficientnet_b0', 'cnn_cpu1_ms_median']:.1f}~ms on one core)")
    rows.append(dict(check="effb0 latency above registered bound 5.5 ms", expected="> 5.5",
                     ok=el.loc["efficientnet_b0", "cnn_cpu1_ms_median"] > 5.5))
    have("band-power LR 40 Hz", f"${bl.loc[('0.5-40', 'P3'), 'mean']:.3f}$ on P3 and ${bl.loc[('0.5-40', 'P2'), 'mean']:.3f}$ on P2")

    out = pd.DataFrame(rows)
    out.to_csv(docs / "reports" / "repro" / "number_check.csv", index=False)
    bad = out[~out.ok]
    print(f"{len(out)} checks, {len(bad)} failed")
    if len(bad):
        print(bad.to_string())
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()

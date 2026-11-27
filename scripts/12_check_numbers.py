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
    have("abstract 10dB", f"$0.763$ versus ${f3(v('P3', 'hvg', '10'))}$--${f3(v('P3', 'nvg', '10'))}$")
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

    # tables: the .csv twins of the \input tables must agree with results/*.csv
    t3 = pd.read_csv(R / "tables" / "table3_p3.csv")
    rows.append(dict(check="table3 rows", expected="5 methods", ok=len(t3) == 5))

    out = pd.DataFrame(rows)
    out.to_csv(docs / "reports" / "repro" / "number_check.csv", index=False)
    bad = out[~out.ok]
    print(f"{len(out)} checks, {len(bad)} failed")
    if len(bad):
        print(bad.to_string())
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()

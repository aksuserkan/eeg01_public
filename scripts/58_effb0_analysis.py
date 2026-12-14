"""Second backbone control (EfficientNet-B0): analysis (pre-registration docs/reports/preregistration_effb0.md §4).
No training.

Outputs (docs/results): effb0_metrics.csv, effb0_change.csv, effb0_pairs.csv, effb0_decision.json,
tables/tableS8_effb0.tex.
--dry-run: reads the ResNet18 `fixed`-arm runs in place of the EfficientNet-B0 runs and writes to --out (a check of
the code path before any EfficientNet-B0 model exists; every change must then be 0 and tau_b 1).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

from eeg02 import backbone  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.eval import fold_metrics  # noqa: E402
from eeg02.phase11 import corrected_ci  # noqa: E402
from eeg02.phase9 import BASES, METHODS, PAIRS, REPS_M, SEEDS, nb_ratio, split_folds  # noqa: E402
from eeg02.splits import load_split  # noqa: E402
from eeg02.stats import corrected_resampled_ttest, holm  # noqa: E402
from eeg02.train import is_done, run_dir  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--out", type=Path, default=None)
a = ap.parse_args()
cfg = load_config()
RES = docs_root(cfg) / "results"
OUT = a.out or RES
assert a.dry_run == (a.out is not None and a.out != RES), "--dry-run needs --out outside docs/results, and only then"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
PREFIX = "" if a.dry_run else backbone.PREFIX
IMG_IN = backbone.METHODS                       # image-input methods: network changes
N_BOOT, BOOT_SEED = 2000, 42

rows, commits = [], {}
for P in ("P3", "P2"):
    for m in IMG_IN:
        for r, k in split_folds(cfg):
            for t in SEEDS:
                d = run_dir(cfg, P, PREFIX + m, r, k, None, t)
                assert is_done(d), d
                s = json.loads((d / "summary.json").read_text())
                commits[(s["commit"], s["dirty"])] = commits.get((s["commit"], s["dirty"]), 0) + 1
                q = pd.read_csv(d / "oof_pred.csv")
                assert list(q.seg_id) == load_split(cfg, P, r, k)["test"]
                rows.append(dict(protocol=P, method=m, rep=r, fold=k, t=t,
                                 **fold_metrics(q.y_true.to_numpy(), q.y_pred.to_numpy(), q.y_prob.to_numpy(), P)))
df = pd.DataFrame(rows)
assert len(df) == 2 * len(IMG_IN) * 15 * len(SEEDS)
df.to_csv(OUT / "effb0_metrics.csv", index=False)
ref = pd.read_csv(RES / "d1b_metrics.csv").query("arm=='fixed'")


def vec(d, P, m):
    v = d[(d.protocol == P) & (d.method == m)].groupby(["rep", "fold"]).macro_f1.mean().sort_index()
    assert len(v) == 15, (P, m)
    return v.to_numpy()


ch, pr, dec = [], [], {}
for P in ("P3", "P2"):
    ra = nb_ratio(cfg, P)
    r18 = {m: vec(ref, P, m) for m in METHODS}
    b0 = {m: vec(df, P, m) for m in IMG_IN}
    mix = {**b0, "resnet1d": r18["resnet1d"]}          # 1D-ResNet has no image input: unchanged

    # S1: change of each image-input method (B0 - R18), Holm over 5
    b = [dict(protocol=P, method=m, f1_r18=r18[m].mean(), sd_r18=r18[m].std(ddof=1), f1_b0=b0[m].mean(),
              sd_b0=b0[m].std(ddof=1), ci_lo=corrected_ci(b0[m] - r18[m], ra)[0],
              ci_hi=corrected_ci(b0[m] - r18[m], ra)[1], **corrected_resampled_ttest(b0[m], r18[m], ra)) for m in IMG_IN]
    for x, p in zip(b, holm([x["p"] for x in b])):
        x["p_holm"] = p
    ch += b

    # S3: all 15 pairs with EfficientNet-B0 for image inputs, Holm over 15
    b = [dict(protocol=P, method_a=x, method_b=y, **corrected_resampled_ttest(mix[x], mix[y], ra)) for x, y in PAIRS]
    for x, p in zip(b, holm([x["p"] for x in b])):
        x["p_holm"] = p
        x["ci_lo"], x["ci_hi"] = corrected_ci(mix[x["method_a"]] - mix[x["method_b"]], ra)
    pr += b

    # Primary (P3): gap STFT - Connectogram, both networks; paired change
    g18, gb0 = r18["stft"] - r18["connectogram"], b0["stft"] - b0["connectogram"]
    t = corrected_resampled_ttest(gb0, g18, ra)
    cat = "GAP_REVERSES" if gb0.mean() <= 0 else ("GAP_PERSISTS" if gb0.mean() >= .5 * g18.mean() else "GAP_SHRINKS")

    # S2: rank agreement of the five image-input methods (Kendall tau_b of means), split-fold bootstrap
    M18 = np.stack([r18[m] for m in IMG_IN])
    Mb0 = np.stack([b0[m] for m in IMG_IN])
    tau = kendalltau(M18.mean(1), Mb0.mean(1)).statistic
    rng = np.random.default_rng(BOOT_SEED)
    tb = []
    for _ in range(N_BOOT):
        i = rng.integers(0, 15, 15)
        tb.append(kendalltau(M18[:, i].mean(1), Mb0[:, i].mean(1)).statistic)
    tb = np.asarray(tb, float)

    # S4 / S5
    above = [m for m in REPS_M if all(mix[m].mean() > mix[x].mean() for x in BASES)]
    best = max(REPS_M, key=lambda m: b0[m].mean())
    gbest = b0["stft"] - b0[best]
    dec[P] = dict(primary=P == "P3", gap_r18=g18.mean(), gap_b0=gb0.mean(), gap_b0_ci=corrected_ci(gb0, ra),
                  change=t["mean_diff"], change_ci=corrected_ci(gb0 - g18, ra), change_p=t["p"], category=cat,
                  tau_b=tau, tau_b_boot_ci=[float(np.nanpercentile(tb, 2.5)), float(np.nanpercentile(tb, 97.5))],
                  tau_b_boot_nan=int(np.isnan(tb).sum()),
                  rank_r18=sorted(IMG_IN, key=lambda m: -r18[m].mean()),
                  rank_b0=sorted(IMG_IN, key=lambda m: -b0[m].mean()),
                  images_with_higher_mean_than_both_baselines=above,
                  best_image_b0=best, gap_stft_best_image_b0=gbest.mean(), gap_stft_best_image_b0_ci=corrected_ci(gbest, ra))
ch, pr = pd.DataFrame(ch), pd.DataFrame(pr)
ch.to_csv(OUT / "effb0_change.csv", index=False)
pr.to_csv(OUT / "effb0_pairs.csv", index=False)
dec["dry_run"] = a.dry_run
dec["runs_by_commit"] = [dict(commit=c, dirty=d, n=n) for (c, d), n in commits.items()]
(OUT / "effb0_decision.json").write_text(json.dumps(dec, indent=1) + "\n")

LAB = dict(zip(METHODS, ["Connectogram", "NVG", "HVG", "RP", "STFT", "1D-ResNet"]))
pm = lambda a_, s: f"{a_:.3f} $\\pm$ {s:.3f}"  # noqa: E731
pv = lambda p: "$<$0.001" if p < .001 else f"{p:.3f}"  # noqa: E731
c = ch.set_index(["protocol", "method"])
L = []
for m in IMG_IN:
    if m == "stft":
        L.append("\\midrule")
    L.append(f"{LAB[m]} & " + " & ".join(
        f"{pm(z.f1_r18, z.sd_r18)} & {pm(z.f1_b0, z.sd_b0)} & {f'{z.mean_diff:+.3f}'.replace('-', '$-$')} ({pv(z.p_holm)})"
        for z in (c.loc[(P, m)] for P in ("P3", "P2"))) + " \\\\")
(OUT / "tables" / "tableS8_effb0.tex").write_text(
    "% auto-generated by scripts/58_effb0_analysis.py - do not edit\n\\begin{tabular}{lcccccc}\n\\toprule\n"
    " & \\multicolumn{3}{c}{P3} & \\multicolumn{3}{c}{P2} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
    "Input & ResNet18 & EfficientNet-B0 & Change ($p$) & ResNet18 & EfficientNet-B0 & Change ($p$) \\\\\n\\midrule\n"
    + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
print(ch.round(4).to_string()); print(pr.round(4).to_string()); print(json.dumps(dec, indent=1))

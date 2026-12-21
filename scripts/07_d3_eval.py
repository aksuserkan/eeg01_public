"""Phase 5 (D3): evaluate frozen D1 checkpoints on clean + noisy TEST segments (no retraining).

Per run (protocol, method, rep, fold): best.pt -> predictions for clean and every SNR x realization.
Sanity: clean predictions must reproduce D1 oof_pred.csv (labels identical, probs ~equal); otherwise abort.
Per-run predictions are kept in runs/.../d3_pred.csv (resumable: existing files are reused).

Outputs (results/):
  d3_noise_runs.csv     run x SNR x realization metrics
  d3_noise.csv          run x SNR, realizations averaged; delta_f1 = F1(clean) - F1(SNR)
  d3_noise_summary.csv  protocol x method x SNR: mean/std over the 15 runs
  d3_noise_auc.csv      area under the degradation curve per run + summary
  d3_sanity.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.eval import fold_metrics  # noqa: E402
from eeg01.noise import N_REALIZATIONS, SNRS_DB, assert_noise_only_test, subdir  # noqa: E402
from eeg01.splits import assert_no_leak, load_split  # noqa: E402
from eeg01.train import build_model, git_info, load_images, predict, run_dir, seed_all  # noqa: E402

METHODS = ["connectogram", "nvg", "hvg", "rp"]
NC = {"P3": 3, "P2": 2}
CONDS = [("clean", None, None)] + [(f"{snr}", snr, s) for snr in SNRS_DB for s in range(N_REALIZATIONS)]
LEVELS = ["10", "20", "30", "clean"]  # ordinal x-axis for the degradation curve (equally spaced)

cfg = load_config()
root = data_root(cfg)
docs = docs_root(cfg)
res = docs / "results"
gi = git_info(cfg)
if gi["dirty"]:
    print("WARNING: uncommitted changes; commit hash refers to HEAD only", file=sys.stderr)
seed_all(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

runs = [(P, m, r, k) for P in ("P3", "P2") for m in METHODS for r in cfg["splits"]["repeats"]
        for k in range(cfg["splits"]["n_folds"])]
rows, sanity, t0 = [], [], time.time()
for i, (P, m, r, k) in enumerate(runs, 1):
    d = run_dir(cfg, P, m, r, k)
    sp = load_split(cfg, P, r, k)
    assert_no_leak(sp)
    out = d / "d3_pred.csv"
    if out.exists():
        pr = pd.read_csv(out, dtype={"snr": str})
    else:
        model = build_model(NC[P], cfg["train"]["dropout"], pretrained=False).to(dev)
        model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
        parts = []
        for snr_lbl, snr, s in CONDS:
            if snr is not None:
                assert_noise_only_test(sp["test"], sp)  # the only segments we load noisy images for
            X = load_images(cfg, m, sp["test"], subdir(snr, s))
            p = predict(model, X, dev)
            df = pd.DataFrame(dict(seg_id=sp["test"], snr=snr_lbl, realization=-1 if s is None else s,
                                   y_prob=p[:, -1], y_pred=p.argmax(1)))
            for c in range(NC[P]):
                df[f"prob_{c}"] = p[:, c]
            parts.append(df)
        pr = pd.concat(parts, ignore_index=True)
        pr.to_csv(out, index=False)

    # Sanity: clean == D1
    oof = pd.read_csv(d / "oof_pred.csv")
    cl = pr[pr.snr == "clean"].reset_index(drop=True)
    assert list(cl.seg_id) == list(oof.seg_id)
    n_diff = int((cl.y_pred.to_numpy() != oof.y_pred.to_numpy()).sum())
    max_dp = float(np.abs(cl[[f"prob_{c}" for c in range(NC[P])]].to_numpy()
                          - oof[[f"prob_{c}" for c in range(NC[P])]].to_numpy()).max())
    sanity.append(dict(protocol=P, method=m, rep=r, fold=k, n_label_diff=n_diff, max_abs_prob_diff=max_dp))
    if n_diff:
        sys.exit(f"STOP: clean predictions differ from D1 for {P}/{m}/rep{r}_fold{k}: {n_diff} labels")

    y = oof.set_index("seg_id")["y_true"]
    for (snr_lbl, real), g in pr.groupby(["snr", "realization"]):
        yt = y.loc[g.seg_id].to_numpy()
        rows.append(dict(protocol=P, method=m, rep=r, fold=k, snr=snr_lbl, realization=real, n_test=len(g),
                         **fold_metrics(yt, g.y_pred.to_numpy(), g.y_prob.to_numpy(), P)))
    el = time.time() - t0
    print(f"\r[{i:3d}/{len(runs)}] {P} {m:12s} rep{r}_fold{k}  {el:5.0f}s elapsed, ETA {el / i * (len(runs) - i):4.0f}s",
          end="", flush=True)
print()

cols = ["accuracy", "macro_f1", "ictal_recall", "ictal_precision", "balanced_acc", "kappa", "roc_auc"]
dr = pd.DataFrame(rows)
dr.to_csv(res / "d3_noise_runs.csv", index=False)

# Realizations averaged per run (+ std across realizations)
key = ["protocol", "method", "rep", "fold", "snr"]
g = dr.groupby(key)
dm = g[cols].mean().reset_index()
for c in ("accuracy", "macro_f1", "ictal_recall"):
    dm[f"{c}_real_std"] = g[c].std(ddof=1).fillna(0.0).to_numpy()
dm["n_realizations"] = g.size().to_numpy()
clean = dm[dm.snr == "clean"].set_index(["protocol", "method", "rep", "fold"])
idx = dm.set_index(["protocol", "method", "rep", "fold"]).index
for c in ("accuracy", "macro_f1", "ictal_recall"):
    dm[f"delta_{c}"] = clean.loc[idx, c].to_numpy() - dm[c].to_numpy()
dm = dm.rename(columns={"delta_macro_f1": "delta_f1"})
dm.to_csv(res / "d3_noise.csv", index=False)

# Sanity against D1 metrics table
d1 = pd.read_csv(res / "d1_metrics.csv").set_index(["protocol", "method", "rep", "fold"])
cm = dm[dm.snr == "clean"].set_index(["protocol", "method", "rep", "fold"])
max_metric_diff = float(max((cm[c] - d1.loc[cm.index, c]).abs().max() for c in ("accuracy", "macro_f1", "ictal_recall")))

# Summary over the 15 runs
summ_cols = ["accuracy", "macro_f1", "ictal_recall", "delta_f1", "delta_accuracy", "delta_ictal_recall"]
gs = dm.groupby(["protocol", "method", "snr"])
summ = gs[summ_cols].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ["n_runs"] = gs.size()
summ = summ.reset_index()
summ["snr"] = pd.Categorical(summ.snr, ["clean", "30", "20", "10"], ordered=True)
summ = summ.sort_values(["protocol", "method", "snr"])
summ.to_csv(res / "d3_noise_summary.csv", index=False)


# Area under the Macro-F1 degradation curve: ordinal SNR levels 10,20,30,clean equally spaced, trapezoid,
# normalized to [0,1] (= 1 for a perfect, noise-invariant classifier). Also area under the ΔF1 curve.
def _area(v):
    return float(np.trapezoid(v, dx=1.0) / (len(v) - 1))


arows = []
for (P, m, r, k), gg in dm.groupby(["protocol", "method", "rep", "fold"]):
    gg = gg.set_index("snr").loc[LEVELS]
    arows.append(dict(protocol=P, method=m, rep=r, fold=k, auc_f1=_area(gg.macro_f1.to_numpy()),
                      auc_delta_f1=_area(gg.delta_f1.to_numpy()),
                      auc_f1_rel=_area(gg.macro_f1.to_numpy()) / gg.loc["clean", "macro_f1"]))
da = pd.DataFrame(arows)
asum = da.groupby(["protocol", "method"])[["auc_f1", "auc_delta_f1", "auc_f1_rel"]].agg(["mean", "std"])
asum.columns = [f"{a}_{b}" for a, b in asum.columns]
asum = asum.reset_index()
pd.concat([da.assign(level="run"), asum.assign(level="summary")], ignore_index=True).to_csv(
    res / "d3_noise_auc.csv", index=False)

ds = pd.DataFrame(sanity)
(res / "d3_sanity.json").write_text(json.dumps(dict(
    n_runs=len(ds), total_label_diff=int(ds.n_label_diff.sum()), max_abs_prob_diff=float(ds.max_abs_prob_diff.max()),
    max_metric_diff_vs_d1=max_metric_diff, git=gi), indent=1))
print(f"Sanity: label diffs={int(ds.n_label_diff.sum())}, max |dprob|={ds.max_abs_prob_diff.max():.2e}, "
      f"max |dmetric| vs D1={max_metric_diff:.2e}")
if max_metric_diff > 1e-9:
    sys.exit("STOP: clean metrics inconsistent with D1")

pd.set_option("display.width", 250)
pd.set_option("display.precision", 3)
for P in ("P3", "P2"):
    s = summ[summ.protocol == P]
    print(f"\n{P}")
    print(s[["method", "snr", "accuracy_mean", "macro_f1_mean", "macro_f1_std", "ictal_recall_mean", "delta_f1_mean"]]
          .to_string(index=False))
    print(asum[asum.protocol == P].to_string(index=False))

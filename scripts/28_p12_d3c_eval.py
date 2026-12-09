"""Phase 12 (D3c): frozen Phase 9 checkpoints (6 methods x 2 arms x P3/P2 x 15 split-folds x 3 seeds; unique run
directories evaluated once) on clean + perturbed TEST segments: pink, 50 Hz powerline, EMG-like, EOG-like at 30/20/10 dB,
5 realizations. No retraining. Pre-registration: docs/reports/preregistration_phase12.md.

Per run: runs/.../d3c_pred.csv (resumable). Sanity: clean predictions == Phase 9 oof_pred.csv (labels identical,
metrics identical; max |dprob| and bit-identity reported); noisy seg_ids ⊆ fold test list (asserted per run).

Outputs (docs/results):
  d3c_noise_runs.csv     arm x protocol x method x rep x fold x seed x type x SNR x realization
  d3c_noise.csv          split-fold level (realizations, then seeds averaged); delta_f1, rel_loss, delta_ictal_recall
  d3c_noise_summary.csv  arm x protocol x method x type x SNR: mean/std over 15 split-folds (+ AWGN D3b reference rows)
  d3c_sanity.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from eeg02 import train as T  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.eval import fold_metrics  # noqa: E402
from eeg02.noise import N_REALIZATIONS, SNRS_DB, TYPES, assert_noise_only_test, type_subdir  # noqa: E402
from eeg02.phase9 import ARMS, METHODS, SEEDS, arm_dir, load_selection, split_folds  # noqa: E402
from eeg02.phase11 import brier_multiclass, ece  # noqa: E402
from eeg02.splits import assert_no_leak, load_split  # noqa: E402

NC = {"P3": 3, "P2": 2}
CONDS = [("clean", "clean", None, None)] + [(k, str(snr), snr, s) for k in TYPES for snr in SNRS_DB
                                             for s in range(N_REALIZATIONS)]
cfg = load_config()
RES = docs_root(cfg) / "results"
sel = load_selection(cfg)
gi = T.git_info(cfg)
if gi["dirty"]:
    print("WARNING: uncommitted changes; commit hash refers to HEAD only", file=sys.stderr)
T.seed_all(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# unique run directories, grouped by method (input caches are cleared between methods to bound RAM)
runs = sorted({(m, P, r, k, t, str(arm_dir(cfg, sel, arm, P, m, r, k, t)))
               for arm in ARMS for P in ("P3", "P2") for m in METHODS for r, k in split_folds(cfg) for t in SEEDS})
mrows, sanity, t0, cur = [], [], time.time(), None
for i, (m, P, r, k, t, d) in enumerate(runs, 1):
    if m != cur:
        T._IMG_CACHE.clear(), T._SIG_CACHE.clear()
        cur = m
    d = Path(d)
    sp = load_split(cfg, P, r, k)
    assert_no_leak(sp)
    out = d / "d3c_pred.csv"
    if out.exists():
        pr = pd.read_csv(out, dtype={"snr": str})
    else:
        model = T.build_net(m, NC[P], cfg["train"]["dropout"], pretrained=False).to(dev)
        model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
        parts = []
        for kind, lbl, snr, s in CONDS:
            sub = "clean" if snr is None else type_subdir(kind, snr, s)
            if snr is not None:
                assert_noise_only_test(sp["test"], sp)  # the only segments loaded perturbed
            p = T.predict(model, T.load_inputs(cfg, m, sp["test"], sub), dev, prep=T.prep_fn(m))
            df = pd.DataFrame(dict(seg_id=sp["test"], type=kind, snr=lbl, realization=-1 if s is None else s,
                                   y_prob=p[:, -1], y_pred=p.argmax(1)))
            for c in range(NC[P]):
                df[f"prob_{c}"] = p[:, c]
            parts.append(df)
        pr = pd.concat(parts, ignore_index=True)
        tmp = out.with_suffix(".tmp.csv")
        pr.to_csv(tmp, index=False)
        tmp.rename(out)
    assert set(pr.seg_id) <= set(sp["test"]), d
    oof = pd.read_csv(d / "oof_pred.csv")
    cl = pr[pr.type == "clean"].reset_index(drop=True)
    assert list(cl.seg_id) == list(oof.seg_id)
    pc = [f"prob_{c}" for c in range(NC[P])]
    n_diff = int((cl.y_pred.to_numpy() != oof.y_pred.to_numpy()).sum())
    sanity.append(dict(run=str(d), n_label_diff=n_diff,
                       max_abs_prob_diff=float(np.abs(cl[pc].to_numpy() - oof[pc].to_numpy()).max()),
                       bit_identical=bool(np.array_equal(cl[pc].to_numpy(), oof[pc].to_numpy()))))
    if n_diff:
        sys.exit(f"STOP: clean predictions differ from D1b for {d}: {n_diff} labels")
    y = oof.set_index("seg_id")["y_true"]
    for (kind, lbl, real), g in pr.groupby(["type", "snr", "realization"], sort=False):
        yt = y.loc[g.seg_id].to_numpy()
        prob = g[pc].to_numpy()
        mrows.append(dict(run=str(d), type=kind, snr=lbl, realization=real,
                          **fold_metrics(yt, g.y_pred.to_numpy(), g.y_prob.to_numpy(), P),
                          brier=brier_multiclass(prob, yt), ece=ece(prob, yt)))
    el = time.time() - t0
    print(f"\r[{i}/{len(runs)}] {m:12s} {P} rep{r}_fold{k}_t{t}  {el:5.0f}s ETA {el / i * (len(runs) - i):5.0f}s",
          end="", flush=True)
print()

# ------------------------------------------------------------------ expand to arms, aggregate
met = pd.DataFrame(mrows)
keys = pd.DataFrame([dict(arm=arm, protocol=P, method=m, rep=r, fold=k, t=t, run=str(arm_dir(cfg, sel, arm, P, m, r, k, t)))
                     for arm in ARMS for P in ("P3", "P2") for m in METHODS for r, k in split_folds(cfg) for t in SEEDS])
dr = keys.merge(met, on="run", how="left", validate="many_to_many")
assert dr.macro_f1.notna().all() and len(dr) == len(keys) * len(CONDS)
dr.drop(columns="run").to_csv(RES / "d3c_noise_runs.csv", index=False)

cols = ["accuracy", "macro_f1", "ictal_recall", "ictal_precision", "balanced_acc", "kappa", "roc_auc", "brier", "ece"]
sf = ["arm", "protocol", "method", "rep", "fold"]
dm = (dr.groupby(sf + ["t", "type", "snr"])[cols].mean()          # realizations
        .groupby(sf + ["type", "snr"])[cols].mean().reset_index())  # seeds
clean = dm[dm.type == "clean"].set_index(sf)
ix = dm.set_index(sf).index
dm["delta_f1"] = clean.loc[ix, "macro_f1"].to_numpy() - dm.macro_f1.to_numpy()
dm["rel_loss"] = dm.delta_f1 / clean.loc[ix, "macro_f1"].to_numpy()
dm["delta_ictal_recall"] = clean.loc[ix, "ictal_recall"].to_numpy() - dm.ictal_recall.to_numpy()
dm.to_csv(RES / "d3c_noise.csv", index=False)

# sanity vs d1b (clean, seed-averaged)
d1b = pd.read_csv(RES / "d1b_metrics.csv").groupby(sf)[["macro_f1", "accuracy", "ictal_recall"]].mean()
max_metric_diff = float(max((clean[c] - d1b.loc[clean.index, c]).abs().max() for c in ("macro_f1", "accuracy", "ictal_recall")))

# summary (+ AWGN reference from D3b; F1/recall/ΔF1 only)
sc = ["macro_f1", "ictal_recall", "accuracy", "balanced_acc", "brier", "ece", "delta_f1", "rel_loss", "delta_ictal_recall"]
gs = dm.groupby(["arm", "protocol", "method", "type", "snr"])
summ = gs[sc].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ["n_splitfolds"] = gs.size()
summ = summ.reset_index()
d3b = pd.read_csv(RES / "d3b_noise.csv", dtype={"snr": str})
d3b = d3b[d3b.snr != "clean"]
d3b_cl = clean.reset_index().set_index(sf)
ixb = d3b.set_index(sf).index
d3b = d3b.assign(type="awgn_ref", rel_loss=d3b.delta_f1 / d3b_cl.loc[ixb, "macro_f1"].to_numpy(),
                 delta_ictal_recall=d3b_cl.loc[ixb, "ictal_recall"].to_numpy() - d3b.ictal_recall.to_numpy())
ga = d3b.groupby(["arm", "protocol", "method", "type", "snr"])
sa = ga[["macro_f1", "ictal_recall", "accuracy", "balanced_acc", "delta_f1", "rel_loss", "delta_ictal_recall"]].agg(["mean", "std"])
sa.columns = [f"{a}_{b}" for a, b in sa.columns]
sa["n_splitfolds"] = ga.size()
summ = pd.concat([summ, sa.reset_index()], ignore_index=True)
summ["snr"] = pd.Categorical(summ.snr, ["clean", "30", "20", "10"], ordered=True)
summ["type"] = pd.Categorical(summ.type, ["clean", *TYPES, "awgn_ref"], ordered=True)
summ = summ.sort_values(["arm", "protocol", "method", "type", "snr"])
summ.to_csv(RES / "d3c_noise_summary.csv", index=False)

ds = pd.DataFrame(sanity)
(RES / "d3c_sanity.json").write_text(json.dumps(dict(
    n_unique_runs=len(ds), n_arm_runs=len(keys), total_label_diff=int(ds.n_label_diff.sum()),
    n_bit_identical=int(ds.bit_identical.sum()), max_abs_prob_diff=float(ds.max_abs_prob_diff.max()),
    max_metric_diff_vs_d1b=max_metric_diff, noisy_subset_of_test="asserted per run", git=gi), indent=1))
print(f"sanity: label diffs {int(ds.n_label_diff.sum())}, bit-identical {int(ds.bit_identical.sum())}/{len(ds)}, "
      f"max|dprob| {ds.max_abs_prob_diff.max():.2e}, max|dmetric| vs d1b {max_metric_diff:.2e}")
if max_metric_diff > 1e-9:
    sys.exit("STOP: clean metrics inconsistent with D1b")
pd.set_option("display.width", 250)
s = summ[(summ.arm == "lr_tuned") & (summ.protocol == "P3")]
print(s.pivot_table(index=["type", "snr"], columns="method", values="macro_f1_mean", observed=True)[METHODS]
      .round(3).to_string())

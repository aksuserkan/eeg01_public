"""Phase 9 D3b: frozen checkpoints of both arms on clean + noisy TEST segments (AWGN 30/20/10 dB, 5 realizations;
same generator and seeds as Phase 5). No retraining. Sanity: clean predictions == D1b oof_pred.csv (labels identical,
max |dprob| reported). Per-run predictions cached in runs/.../d3b_pred.csv (resumable; Phase 5 d3_pred.csv untouched).

Outputs (docs/results): d3b_noise.csv (arm x protocol x method x split-fold x SNR; seeds and realizations averaged),
d3b_noise_summary.csv, d3b_sanity.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.eval import fold_metrics  # noqa: E402
from eeg02.noise import N_REALIZATIONS, SNRS_DB, assert_noise_only_test, subdir  # noqa: E402
from eeg02.phase9 import ARMS, METHODS, SEEDS, arm_dir, load_selection, split_folds  # noqa: E402
from eeg02.splits import assert_no_leak, load_split  # noqa: E402
from eeg02.train import build_net, git_info, load_inputs, predict, prep_fn, seed_all  # noqa: E402

NC = {"P3": 3, "P2": 2}
CONDS = [("clean", None, None)] + [(f"{snr}", snr, s) for snr in SNRS_DB for s in range(N_REALIZATIONS)]
cfg = load_config()
RES = docs_root(cfg) / "results"
sel = load_selection(cfg)
seed_all(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

runs = sorted({(P, m, r, k, t, str(arm_dir(cfg, sel, arm, P, m, r, k, t)))
               for arm in ARMS for P in ("P3", "P2") for m in METHODS for r, k in split_folds(cfg) for t in SEEDS})
preds, sanity, t0 = {}, [], time.time()
for i, (P, m, r, k, t, d) in enumerate(runs, 1):
    d = Path(d)
    sp = load_split(cfg, P, r, k)
    assert_no_leak(sp)
    out = d / "d3b_pred.csv"
    if out.exists():
        pr = pd.read_csv(out, dtype={"snr": str})
    else:
        model = build_net(m, NC[P], cfg["train"]["dropout"], pretrained=False).to(dev)
        model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
        parts = []
        for lbl, snr, s in CONDS:
            if snr is not None:
                assert_noise_only_test(sp["test"], sp)
            p = predict(model, load_inputs(cfg, m, sp["test"], subdir(snr, s)), dev, prep=prep_fn(m))
            df = pd.DataFrame(dict(seg_id=sp["test"], snr=lbl, realization=-1 if s is None else s,
                                   y_prob=p[:, -1], y_pred=p.argmax(1)))
            for c in range(NC[P]):
                df[f"prob_{c}"] = p[:, c]
            parts.append(df)
        pr = pd.concat(parts, ignore_index=True)
        pr.to_csv(out, index=False)
    oof = pd.read_csv(d / "oof_pred.csv")
    cl = pr[pr.snr == "clean"].reset_index(drop=True)
    assert list(cl.seg_id) == list(oof.seg_id)
    pc = [f"prob_{c}" for c in range(NC[P])]
    n_diff = int((cl.y_pred.to_numpy() != oof.y_pred.to_numpy()).sum())
    sanity.append(dict(run=str(d), n_label_diff=n_diff,
                       max_abs_prob_diff=float(np.abs(cl[pc].to_numpy() - oof[pc].to_numpy()).max()),
                       bit_identical=bool(np.array_equal(cl[pc].to_numpy(), oof[pc].to_numpy()))))
    if n_diff:
        sys.exit(f"STOP: clean predictions differ from D1b for {d}: {n_diff} labels")
    preds[str(d)] = (pr, oof.set_index("seg_id")["y_true"])
    if i % 20 == 0 or i == len(runs):
        el = time.time() - t0
        print(f"\r[{i}/{len(runs)}] {el:4.0f}s ETA {el / i * (len(runs) - i):4.0f}s", end="", flush=True)
print()

rows = []
for arm in ARMS:
    for P in ("P3", "P2"):
        for m in METHODS:
            for r, k in split_folds(cfg):
                for t in SEEDS:
                    pr, y = preds[str(arm_dir(cfg, sel, arm, P, m, r, k, t))]
                    for (lbl, real), g in pr.groupby(["snr", "realization"]):
                        rows.append(dict(arm=arm, protocol=P, method=m, rep=r, fold=k, t=t, snr=lbl, realization=real,
                                         **fold_metrics(y.loc[g.seg_id].to_numpy(), g.y_pred.to_numpy(),
                                                        g.y_prob.to_numpy(), P)))
dr = pd.DataFrame(rows)
cols = ["accuracy", "macro_f1", "ictal_recall", "balanced_acc", "kappa", "roc_auc"]
dm = dr.groupby(["arm", "protocol", "method", "rep", "fold", "snr"])[cols].mean().reset_index()
clean = dm[dm.snr == "clean"].set_index(["arm", "protocol", "method", "rep", "fold"])
ix = dm.set_index(["arm", "protocol", "method", "rep", "fold"]).index
dm["delta_f1"] = clean.loc[ix, "macro_f1"].to_numpy() - dm.macro_f1.to_numpy()
dm.to_csv(RES / "d3b_noise.csv", index=False)

# sanity vs d1b metrics (clean, seed-averaged)
d1b = pd.read_csv(RES / "d1b_metrics.csv")
d1s = d1b.groupby(["arm", "protocol", "method", "rep", "fold"])["macro_f1"].mean()
max_metric_diff = float((clean["macro_f1"] - d1s.loc[clean.index]).abs().max())

gs = dm.groupby(["arm", "protocol", "method", "snr"])
summ = gs[["macro_f1", "accuracy", "ictal_recall", "delta_f1"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ["n_splitfolds"] = gs.size()
summ = summ.reset_index()
summ["snr"] = pd.Categorical(summ.snr, ["clean", "30", "20", "10"], ordered=True)
summ.sort_values(["arm", "protocol", "method", "snr"]).to_csv(RES / "d3b_noise_summary.csv", index=False)

ds = pd.DataFrame(sanity)
(RES / "d3b_sanity.json").write_text(json.dumps(dict(
    n_runs=len(ds), total_label_diff=int(ds.n_label_diff.sum()), n_bit_identical=int(ds.bit_identical.sum()),
    max_abs_prob_diff=float(ds.max_abs_prob_diff.max()), max_macro_f1_diff_vs_d1b=max_metric_diff,
    git=git_info(cfg)), indent=1))
print(f"sanity: label diffs {int(ds.n_label_diff.sum())}, bit-identical {int(ds.bit_identical.sum())}/{len(ds)}, "
      f"max|dprob| {ds.max_abs_prob_diff.max():.2e}, max|dF1| vs d1b {max_metric_diff:.2e}")
if max_metric_diff > 1e-9:
    sys.exit("STOP: clean metrics inconsistent with D1b")
s = summ[(summ.arm == "lr_tuned") & (summ.protocol == "P3")]
print(s[["method", "snr", "macro_f1_mean", "macro_f1_std", "delta_f1_mean"]].round(4).to_string(index=False))

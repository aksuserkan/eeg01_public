"""Phase 14 B.3: evaluate `noise_aug` runs (and gather `clean_only` = Phase 9 fixed arm, t = 0) on clean + D3 AWGN +
Phase 12 types x {30,20,10} dB x 5 realizations (cached test images; noisy ids ⊆ fold test, asserted).

noise_aug predictions: runs/{P}/{m}_noiseaug/.../d3n_pred.csv (resumable); clean rows == oof_pred.csv (asserted).
clean_only predictions: existing d3b_pred.csv (AWGN) + d3c_pred.csv (types) of runs/{P}/{m}/rep{r}_fold{k}.
Output: docs/results/noise_aware_runs.csv (arm x protocol x method x rep x fold x type x SNR x realization).
"""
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
from eeg02.noise import N_REALIZATIONS, SNRS_DB, TYPES, assert_noise_only_test, subdir, type_subdir  # noqa: E402
from eeg02.phase9 import METHODS, split_folds  # noqa: E402
from eeg02.splits import assert_no_leak, load_split  # noqa: E402

NC = {"P3": 3, "P2": 2}
CONDS = [("clean", "clean", None, "clean")]
CONDS += [("awgn", str(snr), s, subdir(snr, s)) for snr in SNRS_DB for s in range(N_REALIZATIONS)]
CONDS += [(k, str(snr), s, type_subdir(k, snr, s)) for k in TYPES for snr in SNRS_DB for s in range(N_REALIZATIONS)]
cfg = load_config()
LR = cfg["train"]["lr"]
RES = docs_root(cfg) / "results"
T.seed_all(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def metrics_rows(pr, y, P, base):
    out = []
    pc = f"prob_{NC[P] - 1}"
    for (kind, snr, real), g in pr.groupby(["type", "snr", "realization"], sort=False):
        yt, yp = y.loc[g.seg_id].to_numpy(), g.y_pred.to_numpy()
        shift = float(np.mean(yp[yt > 0] == 0)) if P == "P3" else float(np.mean(yp[yt == 0] == 1))
        out.append(dict(base, type=kind, snr=snr, realization=real, shift_rate=shift,
                        **fold_metrics(yt, yp, g[pc].to_numpy(), P)))
    return out


rows, t0, cur = [], time.time(), None
jobs = [(m, P, r, k) for m in METHODS for P in ("P3", "P2") for r, k in split_folds(cfg)]
for i, (m, P, r, k) in enumerate(jobs, 1):
    if m != cur:
        T._IMG_CACHE.clear(), T._SIG_CACHE.clear()
        cur = m
    sp = load_split(cfg, P, r, k)
    assert_no_leak(sp)
    # ---- noise_aug
    d = T.run_dir(cfg, P, m + T.AUG_SUFFIX, r, k, LR, 0)
    assert T.is_done(d), d
    out = d / "d3n_pred.csv"
    if out.exists():
        pr = pd.read_csv(out, dtype={"snr": str})
    else:
        model = T.build_net(m, NC[P], cfg["train"]["dropout"], pretrained=False).to(dev)
        model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
        parts = []
        for kind, lbl, s, sub in CONDS:
            if sub != "clean":
                assert_noise_only_test(sp["test"], sp)
            p = T.predict(model, T.load_inputs(cfg, m, sp["test"], sub), dev, prep=T.prep_fn(m))
            df = pd.DataFrame(dict(seg_id=sp["test"], type=kind, snr=lbl, realization=-1 if s is None else s,
                                   y_pred=p.argmax(1)))
            for c in range(NC[P]):
                df[f"prob_{c}"] = p[:, c]
            parts.append(df)
        pr = pd.concat(parts, ignore_index=True)
        pr.to_csv(out.with_suffix(".tmp.csv"), index=False)
        out.with_suffix(".tmp.csv").rename(out)
    oof = pd.read_csv(d / "oof_pred.csv")
    cl = pr[pr.type == "clean"]
    assert list(cl.seg_id) == list(oof.seg_id) and np.array_equal(cl.y_pred.to_numpy(), oof.y_pred.to_numpy()), d
    y = oof.set_index("seg_id").y_true
    rows += metrics_rows(pr, y, P, dict(arm="noise_aug", protocol=P, method=m, rep=r, fold=k))
    # ---- clean_only (Phase 9 fixed arm, t = 0): existing D3b / D3c predictions
    d0 = T.run_dir(cfg, P, m, r, k, LR, 0)
    b = pd.read_csv(d0 / "d3b_pred.csv", dtype={"snr": str}).assign(type=lambda z: np.where(z.snr == "clean", "clean",
                                                                                              "awgn"))
    c = pd.read_csv(d0 / "d3c_pred.csv", dtype={"snr": str})
    pr0 = pd.concat([b, c[c.type != "clean"]], ignore_index=True)
    assert set(pr0.seg_id) <= set(sp["test"]) and len(pr0) == len(sp["test"]) * len(CONDS), d0
    y0 = pd.read_csv(d0 / "oof_pred.csv").set_index("seg_id").y_true
    rows += metrics_rows(pr0, y0, P, dict(arm="clean_only", protocol=P, method=m, rep=r, fold=k))
    el = time.time() - t0
    print(f"\r[{i}/{len(jobs)}] {m:12s} {P} rep{r}_fold{k} {el:5.0f}s ETA {el / i * (len(jobs) - i):5.0f}s", end="",
          flush=True)
print()
df = pd.DataFrame(rows)
df.to_csv(RES / "noise_aware_runs.csv", index=False)
q = df[(df.protocol == "P3") & (df.snr.isin(["clean", "10"]))].groupby(["arm", "method", "snr"]).macro_f1.mean()
print(q.unstack().round(3).to_string())

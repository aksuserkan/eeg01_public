"""Phase 14 A.2: band sweep evaluation with frozen Phase 9 checkpoints (`lr_tuned` arm, t in {0,1,2}; no retraining).

Conditions: clean + band{fc}_snr10_s{s} (8 centres x 2 realizations), test segments of each fold only (asserted).
Per run: runs/.../band_pred.csv (resumable). Sanity: clean labels == oof_pred.csv.
Outputs (docs/results): structural_band_runs.csv (run x condition metrics + shift rates).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from eeg01 import train as T  # noqa: E402
from eeg01.config import docs_root, load_config  # noqa: E402
from eeg01.eval import fold_metrics  # noqa: E402
from eeg01.noise import BAND_CENTERS_HZ, BAND_REALIZATIONS, assert_noise_only_test, band_subdir  # noqa: E402
from eeg01.phase9 import METHODS, SEEDS, arm_dir, load_selection, split_folds  # noqa: E402
from eeg01.splits import assert_no_leak, load_split  # noqa: E402

NC = {"P3": 3, "P2": 2}
CONDS = [("clean", None, None)] + [(f"{fc:.2f}", fc, s) for fc in BAND_CENTERS_HZ for s in range(BAND_REALIZATIONS)]
cfg = load_config()
RES = docs_root(cfg) / "results"
sel = load_selection(cfg)
T.seed_all(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
runs = [(m, P, r, k, t, arm_dir(cfg, sel, "lr_tuned", P, m, r, k, t))
        for m in METHODS for P in ("P3", "P2") for r, k in split_folds(cfg) for t in SEEDS]
rows, ndiff, t0, cur = [], 0, time.time(), None
for i, (m, P, r, k, t, d) in enumerate(runs, 1):
    if m != cur:
        T._IMG_CACHE.clear(), T._SIG_CACHE.clear()
        cur = m
    sp = load_split(cfg, P, r, k)
    assert_no_leak(sp)
    out = d / "band_pred.csv"
    if out.exists():
        pr = pd.read_csv(out, dtype={"band": str})
    else:
        model = T.build_net(m, NC[P], cfg["train"]["dropout"], pretrained=False).to(dev)
        model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
        parts = []
        for lbl, fc, s in CONDS:
            sub = "clean" if fc is None else band_subdir(fc, s)
            if fc is not None:
                assert_noise_only_test(sp["test"], sp)
            p = T.predict(model, T.load_inputs(cfg, m, sp["test"], sub), dev, prep=T.prep_fn(m))
            df = pd.DataFrame(dict(seg_id=sp["test"], band=lbl, realization=-1 if s is None else s, y_pred=p.argmax(1)))
            for c in range(NC[P]):
                df[f"prob_{c}"] = p[:, c]
            parts.append(df)
        pr = pd.concat(parts, ignore_index=True)
        pr.to_csv(out.with_suffix(".tmp.csv"), index=False)
        out.with_suffix(".tmp.csv").rename(out)
    oof = pd.read_csv(d / "oof_pred.csv")
    cl = pr[pr.band == "clean"]
    assert list(cl.seg_id) == list(oof.seg_id)
    ndiff += int((cl.y_pred.to_numpy() != oof.y_pred.to_numpy()).sum())
    y = oof.set_index("seg_id").y_true
    for (b, s), g in pr.groupby(["band", "realization"], sort=False):
        yt, yp = y.loc[g.seg_id].to_numpy(), g.y_pred.to_numpy()
        prob_pos = g[f"prob_{NC[P] - 1}"].to_numpy()
        if P == "P3":
            shift = float(np.mean(yp[yt > 0] == 0))           # non-Healthy predicted Healthy
        else:
            shift = float(np.mean(yp[yt == 0] == 1))          # Interictal predicted Ictal
        rows.append(dict(protocol=P, method=m, rep=r, fold=k, t=t, band=b, realization=s, shift_rate=shift,
                         **fold_metrics(yt, yp, prob_pos, P)))
    el = time.time() - t0
    print(f"\r[{i}/{len(runs)}] {m:12s} {P} rep{r}_fold{k}_t{t} {el:5.0f}s ETA {el / i * (len(runs) - i):5.0f}s",
          end="", flush=True)
print()
if ndiff:
    sys.exit(f"STOP: {ndiff} clean label differences vs oof_pred.csv")
df = pd.DataFrame(rows)
df.to_csv(RES / "structural_band_runs.csv", index=False)
(RES / "structural_band_sanity.json").write_text(json.dumps(dict(n_runs=len(runs), clean_label_diff_vs_oof=ndiff,
                                                                 noisy_subset_of_test="asserted per run"), indent=1))
print(df[df.protocol == "P3"].groupby(["method", "band"]).macro_f1.mean().unstack().round(3).to_string())

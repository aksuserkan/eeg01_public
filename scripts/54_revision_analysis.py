"""Revision analyses (post hoc, not registered; no training). See docs/revise.md.

Outputs (docs/results): bandpower_lr.csv, stats_bootstrap_cluster.csv, chb_event_chance.csv, effective_snr.csv,
d1b_confusion.csv, revision_diagnostics.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from eeg02 import chb, chb_train as ct  # noqa: E402
from eeg02.config import data_root, docs_root, load_config  # noqa: E402
from eeg02.data import load_signals, preprocess  # noqa: E402
from eeg02.eval import fold_metrics  # noqa: E402
from eeg02.phase11 import metrics_from_confusion, weighted_confusion  # noqa: E402
from eeg02.phase9 import METHODS, PAIRS, SEEDS, arm_dir, load_selection, percentile_ci, split_folds  # noqa: E402
from eeg02.splits import load_split  # noqa: E402

cfg = load_config()
RES = docs_root(cfg) / "results"
SF, SEL = split_folds(cfg), load_selection(cfg)
ids, Xraw = load_signals(cfg)
X = np.stack([preprocess(x, cfg) for x in Xraw])
pos = {s: i for i, s in enumerate(ids)}
sets = np.array([s[0] for s in ids])

# ---------------------------------------------------------------- 1. relative band-power logistic regression
BANDS = [(.5, 4), (4, 8), (8, 13), (13, 30), (30, 40), (40, 60), (60, 85)]
f = np.fft.rfftfreq(X.shape[1], 1 / cfg["data"]["fs"])
S = np.abs(np.fft.rfft(X * np.hanning(X.shape[1]), axis=1)) ** 2
rows = []
for name, bands in (("0.5-85", BANDS), ("0.5-40", BANDS[:5])):
    pw = np.stack([S[:, (f >= a) & (f < b)].sum(1) for a, b in bands], 1)
    F = np.log(pw / pw.sum(1, keepdims=True))
    for P in ("P3", "P2"):
        lab = np.array([cfg["data"]["labels"][P].get(c, -1) for c in sets])
        for r, k in SF:
            sp = load_split(cfg, P, r, k)
            tr, te = [pos[s] for s in sp["train"]], [pos[s] for s in sp["test"]]
            m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
            pr = m.fit(F[tr], lab[tr]).predict_proba(F[te])
            rows.append(dict(band_hz=name, protocol=P, rep=r, fold=k,
                             **fold_metrics(lab[te], pr.argmax(1), pr[:, -1], P)))
pd.DataFrame(rows).to_csv(RES / "bandpower_lr.csv", index=False)
hf = {s: float(np.median(S[sets == s][:, (f >= 40) & (f < 85)].sum(1) / S[sets == s].sum(1))) for s in "ZONFS"}

# ---------------------------------------------------------------- 2. segment-clustered bootstrap (shared over repetitions)
rows, conf = [], []
B = 10_000
for P, C in (("P3", 3), ("P2", 2)):
    oof = {(m, r, k, t): pd.read_csv(arm_dir(cfg, SEL, "lr_tuned", P, m, r, k, t) / "oof_pred.csv")
           for m in METHODS for r, k in SF for t in SEEDS}
    segs = sorted(set().union(*[set(oof[("stft", r, k, 0)].seg_id) for r, k in SF]))
    ix = {s: i for i, s in enumerate(segs)}
    W = np.random.default_rng(0).multinomial(len(segs), np.full(len(segs), 1 / len(segs)), size=B).astype(float)
    bs, obs = {}, {}
    for m in METHODS:
        v, o, cm = np.zeros(B), 0.0, np.zeros((C, C), int)
        for r, k in SF:
            for t in SEEDS:
                q = oof[(m, r, k, t)]
                y, p = q.y_true.to_numpy(), q.y_pred.to_numpy()
                v += metrics_from_confusion(weighted_confusion(W[:, [ix[s] for s in q.seg_id]], y, p, C), C - 1)["macro_f1"]
                o += metrics_from_confusion(weighted_confusion(np.ones((1, len(y))), y, p, C), C - 1)["macro_f1"][0]
                np.add.at(cm, (y, p), 1)
        n = len(SF) * len(SEEDS)
        bs[m], obs[m] = v / n, o / n
        conf += [dict(protocol=P, method=m, true=i, pred=j, n=int(cm[i, j]), share=cm[i, j] / cm[i].sum())
                 for i in range(C) for j in range(C)]
    for a, b in PAIRS:
        lo, hi = percentile_ci(bs[a] - bs[b])
        rows.append(dict(protocol=P, arm="lr_tuned", method_a=a, method_b=b, estimate=obs[a] - obs[b], ci_lo=lo,
                         ci_hi=hi, B=B))
pd.DataFrame(rows).to_csv(RES / "stats_bootstrap_cluster.csv", index=False)
pd.DataFrame(conf).to_csv(RES / "d1b_confusion.csv", index=False)

# ---------------------------------------------------------------- 3. CHB-MIT: chance level of the event sensitivity
win = ct.windows(cfg)
allw = win[win.label != chb.FLAT]
rec = pd.read_csv(chb.chb_root(cfg) / "records.csv").set_index("record")
sz = pd.read_csv(chb.chb_root(cfg) / "seizures.csv", keep_default_na=False)
by = {r: list(zip(g.onset_s, g.offset_s)) for r, g in sz.groupby("record")}
csel = {(c["method"], c["fold"]): c["selected"] for c in json.loads((RES / "chb_selected.json").read_text())["cells"]}
rows, NS = [], 200
for arm in chb.ARMS:
    for m in chb.METHODS:
        for t in SEEDS:
            p = []
            for k in range(cfg["chbmit"]["n_folds"]):
                z = np.load(ct.run_dir(cfg, m, "c0" if arm == "bonn_frozen" else csel[(m, k)], k, t) / "test_pred.npz")
                p.append(pd.Series(z["p_ictal"], index=z["win"]))
            hitw = allw[pd.concat(p).loc[allw.win].to_numpy() > 0.5]
            det = {r: chb.merge_detections(g.start_s.to_numpy(), g.end_s.to_numpy(), cfg["chbmit"]["cooldown_s"])
                   for r, g in hitw.groupby("record")}
            rng = np.random.default_rng(0)        # same shifts for every method, arm and seed
            obs, null, alarm = 0, np.zeros(NS), 0.0
            for r, d in det.items():
                alarm += sum(b - a for a, b in d)
            for r, iv in by.items():
                d, dur = det.get(r, []), float(rec.loc[r, "duration_s"])
                obs += sum(chb.score_record(d, iv)[0])
                for j, sh in enumerate(rng.uniform(0, dur, NS)):
                    moved = [((a + sh) % dur, (a + sh) % dur + (b - a)) for a, b in iv]
                    null[j] += sum(chb.score_record(d, moved)[0])
            longest = max(b - a for d in det.values() for a, b in d)
            rows.append(dict(arm=arm, method=m, t=t, sensitivity=obs / len(sz), chance=null.mean() / len(sz),
                             alarm_time_share=alarm / rec.duration_s.sum(), longest_alarm_s=longest))
ch = pd.DataFrame(rows)
ch = ch.groupby(["arm", "method"]).agg(sensitivity=("sensitivity", "mean"), chance=("chance", "mean"),
                                       alarm_time_share=("alarm_time_share", "mean"),
                                       longest_alarm_s=("longest_alarm_s", "max")).reset_index()
ch["above_chance"] = ch.sensitivity - ch.chance
ev = pd.read_csv(RES / "chb_events.csv").set_index(["arm", "method"]).event_sensitivity
assert all(abs(ev[(x.arm, x.method)] - x.sensitivity) < 1e-9 for x in ch.itertuples())
ch.to_csv(RES / "chb_event_chance.csv", index=False)

# ---------------------------------------------------------------- 4. effective SNR after the band-pass filter
loss = 10 * np.log10((Xraw ** 2).mean(1) / (X ** 2).mean(1))
pd.DataFrame([dict(set=s, median_db=np.median(loss[sets == s]), q90_db=np.quantile(loss[sets == s], .9),
                   max_db=loss[sets == s].max()) for s in "ZONFS"]).to_csv(RES / "effective_snr.csv", index=False)

# ---------------------------------------------------------------- 5. small diagnostics
cells = json.loads((RES / "lr_selection.json").read_text())["cells"]
best = lambda c: max(x["val_macro_f1"] for x in c["candidates"])  # noqa: E731
tie = {P: float(np.mean([sum(abs(x["val_macro_f1"] - best(c)) < 1e-12 for x in c["candidates"]) > 1
                         for c in cells if c["protocol"] == P])) for P in ("P3", "P2")}
zero = {}
for m in ("connectogram", "nvg", "hvg", "rp", "stft"):
    fs = sorted((data_root(cfg) / "cache" / m / "clean").glob("*.png"))
    assert len(fs) == 500
    zero[m] = float(np.mean([(np.asarray(Image.open(q).convert("RGB")) == 0).mean() for q in fs]))
d1b = pd.read_csv(RES / "d1b_metrics.csv").query("arm=='fixed' and t==0 and method=='connectogram'")
v1 = pd.read_csv(RES / "d1_metrics.csv").query("method=='connectogram'")
ver = {P: dict(v2=float(d1b[d1b.protocol == P].macro_f1.mean()), v1=float(v1[v1.protocol == P].macro_f1.mean()))
       for P in ("P3", "P2")}
(RES / "revision_diagnostics.json").write_text(json.dumps(dict(
    lr_tie_share=tie, zero_pixel_share=zero, connectogram_versions_fixed_lr_seed0=ver, share_power_40_85hz=hf,
    snr_loss_all=dict(median=float(np.median(loss)), max=float(loss.max()))), indent=1) + "\n")
q = pd.read_csv(RES / "bandpower_lr.csv").groupby(["band_hz", "protocol"])
print(q[["accuracy", "macro_f1", "ictal_recall", "kappa", "roc_auc"]].agg(["mean", "std"]).round(3).to_string())
print(pd.DataFrame([r for r in pd.read_csv(RES / "stats_bootstrap_cluster.csv").to_dict("records")]).round(3).to_string())
print(ch.round(3).to_string()); print(pd.read_csv(RES / "effective_snr.csv").round(2))
print((RES / "revision_diagnostics.json").read_text())

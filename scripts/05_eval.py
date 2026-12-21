"""D1 değerlendirme + L10(b) genlik-LR referansı -> results/d1_metrics.csv (+ özet, karışıklık matrisleri)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eeg01 import baseline  # noqa: E402
from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.data import load_signals  # noqa: E402
from eeg01.eval import fold_metrics, oof_confusion, summarize  # noqa: E402
from eeg01.splits import load_split  # noqa: E402
from eeg01.train import run_dir  # noqa: E402

cfg = load_config(); root = data_root(cfg)

docs = docs_root(cfg)
res = docs / "results"; res.mkdir(exist_ok=True)
meta = pd.read_csv(root / "bonn" / "meta.csv").set_index("seg_id")
methods = ["connectogram", "nvg", "hvg", "rp"]
NC = {"P3": 3, "P2": 2}
rows, cms = [], {}
raw_ids, Xraw = load_signals(cfg, preprocessed=False)  # L10(b): ham (ön işlenmemiş) genlik
idx = {s: i for i, s in enumerate(raw_ids)}

for P in ("P3", "P2"):
    ycol = {"P3": "class3", "P2": "class2"}[P]
    for m in methods + ["amplitude_lr"]:
        cm = np.zeros((NC[P], NC[P]), int)
        for r in cfg["splits"]["repeats"]:
            for k in range(cfg["splits"]["n_folds"]):
                if m == "amplitude_lr":
                    sp = load_split(cfg, P, r, k)
                    tr = sp["train"] + sp["val"]  # klasik model: iç val gerekmez; yalnız dış eğitim kısmı
                    ytr = meta.loc[tr, ycol].astype(int).to_numpy()
                    yte = meta.loc[sp["test"], ycol].astype(int).to_numpy()
                    pred = baseline.fit_predict(Xraw[[idx[s] for s in tr]], ytr, Xraw[[idx[s] for s in sp["test"]]], seed=r)
                    oof = pd.DataFrame(dict(seg_id=sp["test"], y_true=yte, y_pred=pred))
                    prob = None
                else:
                    oof = pd.read_csv(run_dir(cfg, P, m, r, k) / "oof_pred.csv")
                    prob = oof["y_prob"].to_numpy()
                assert not oof["seg_id"].duplicated().any()
                rows.append(dict(protocol=P, method=m, rep=r, fold=k, n_test=len(oof),
                                 **fold_metrics(oof["y_true"].to_numpy(), oof["y_pred"].to_numpy(), prob, P)))
                cm += oof_confusion(oof, NC[P])
        cms[(P, m)] = cm
df = pd.DataFrame(rows)
df.to_csv(res / "d1_metrics.csv", index=False)
cols = ["accuracy", "macro_f1", "ictal_recall", "ictal_precision", "balanced_acc", "kappa", "roc_auc"]
summ = summarize(df, cols)
summ.to_csv(res / "d1_summary.csv", index=False)
cmrows = []
for (P, m), cm in cms.items():
    for i in range(cm.shape[0]):
        cmrows.append(dict(protocol=P, method=m, true=i, **{f"pred_{j}": int(cm[i, j]) for j in range(cm.shape[1])}))
pd.DataFrame(cmrows).to_csv(res / "d1_confusion_oof.csv", index=False)
pd.set_option("display.width", 250)
for P in ("P3", "P2"):
    s = summ[summ.protocol == P]
    print(P)
    print(s.set_index("method")[[f"{c}_{t}" for c in cols[:3] + ["kappa"] + (["roc_auc"] if P == "P2" else []) for t in ("mean", "std")]].round(4).to_string())

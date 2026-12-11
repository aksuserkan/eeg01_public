"""Graph features of NVG/HVG + simple classifiers (pre-registration docs/reports/preregistration_graph_features.md).

Outputs (docs/results): graph_features.csv, graph_features_metrics.csv, graph_features_tests.csv,
graph_features_decision.json, tables/tableS8_graph_features.tex
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.data import load_signals  # noqa: E402
from eeg02.eval import fold_metrics  # noqa: E402
from eeg02.graph_features import NAMES, features  # noqa: E402
from eeg02.phase11 import corrected_ci  # noqa: E402
from eeg02.phase9 import nb_ratio, split_folds  # noqa: E402
from eeg02.splits import load_split  # noqa: E402
from eeg02.stats import corrected_resampled_ttest, holm  # noqa: E402

KINDS = ("nvg", "hvg")


def job(x):
    return np.concatenate([features(x, k) for k in KINDS])


if __name__ == "__main__":
    cfg = load_config()
    RES = docs_root(cfg) / "results"
    ids, X = load_signals(cfg, preprocessed=True)
    with Pool(6) as pool:
        F = np.stack(pool.map(job, list(X), chunksize=10))
    pd.DataFrame(F, index=pd.Index(ids, name="seg_id"),
                 columns=[f"{k}_{n}" for k in KINDS for n in NAMES]).to_csv(RES / "graph_features.csv")
    pos = {s: i for i, s in enumerate(ids)}
    cols = {"nvg": slice(0, 24), "hvg": slice(24, 48), "nvg+hvg": slice(0, 48)}
    rows = []
    for P in ("P3", "P2"):
        lab = np.array([cfg["data"]["labels"][P].get(s[0], -1) for s in ids])
        for r, k in split_folds(cfg):
            sp = load_split(cfg, P, r, k)
            tr, te = [pos[s] for s in sp["train"]], [pos[s] for s in sp["test"]]
            for g, c in cols.items():
                for clf, m in (("lr", make_pipeline(StandardScaler(),
                                                    LogisticRegression(class_weight="balanced", max_iter=10000))),
                               ("rf", RandomForestClassifier(500, class_weight="balanced", random_state=42 + r))):
                    pr = m.fit(F[tr][:, c], lab[tr]).predict_proba(F[te][:, c])
                    rows.append(dict(protocol=P, graph=g, clf=clf, rep=r, fold=k,
                                     **fold_metrics(lab[te], pr.argmax(1), pr[:, -1], P)))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "graph_features_metrics.csv", index=False)
    ref = pd.read_csv(RES / "d1b_metrics.csv").query("arm=='lr_tuned'")
    img = lambda P, m: ref[(ref.protocol == P) & (ref.method == m)].groupby(["rep", "fold"]).macro_f1.mean().sort_index().to_numpy()  # noqa: E731
    vec = lambda P, g, c: df[(df.protocol == P) & (df.graph == g) & (df.clf == c)].set_index(["rep", "fold"]).macro_f1.sort_index().to_numpy()  # noqa: E731
    tests = []
    for P in ("P3", "P2"):
        ra = nb_ratio(cfg, P)
        for c in ("lr", "rf"):
            for against in ("image", "stft", "resnet1d"):
                b = []
                for g in KINDS:
                    v, w = vec(P, g, c), img(P, g if against == "image" else against)
                    lo, hi = corrected_ci(v - w, ra)
                    b.append(dict(protocol=P, clf=c, graph=g, against=against, f1_features=v.mean(), f1_ref=w.mean(),
                                  ci_lo=lo, ci_hi=hi, **corrected_resampled_ttest(v, w, ra)))
                for x, p in zip(b, holm([x["p"] for x in b])):
                    x["p_holm"] = p
                tests += b
    tt = pd.DataFrame(tests)
    tt["primary"] = (tt.protocol == "P3") & (tt.clf == "lr") & (tt.against == "image")
    tt.to_csv(RES / "graph_features_tests.csv", index=False)
    dec = {x.graph: dict(category="UNRESOLVED" if x.p_holm >= .05 else
                         ("FEATURES_BETTER" if x.mean_diff > 0 else "FEATURES_WORSE"),
                         f1_features=x.f1_features, f1_image=x.f1_ref, difference=x.mean_diff, ci=[x.ci_lo, x.ci_hi],
                         p_holm=x.p_holm) for x in tt[tt.primary].itertuples()}
    (RES / "graph_features_decision.json").write_text(json.dumps(dec, indent=1) + "\n")
    s = df.groupby(["protocol", "graph", "clf"]).macro_f1.agg(["mean", "std"])
    pm = lambda a, b: f"{a:.3f} $\\pm$ {b:.3f}"  # noqa: E731
    L = []
    for g in (*KINDS, "nvg+hvg"):
        cell = []
        for P in ("P3", "P2"):
            cell.append("--" if "+" in g else pm(img(P, g).mean(), img(P, g).std(ddof=1)))
            cell += [pm(*s.loc[(P, g, c)]) for c in ("lr", "rf")]
        L.append(f"{g.upper().replace('+', ' + ')} & " + " & ".join(cell) + " \\\\")
    (RES / "tables" / "tableS8_graph_features.tex").write_text(
        "% auto-generated by scripts/56_graph_features.py - do not edit\n\\begin{tabular}{lcccccc}\n\\toprule\n"
        " & \\multicolumn{3}{c}{P3} & \\multicolumn{3}{c}{P2} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
        "Graph & Image + ResNet18 & Features + LR & Features + RF & Image + ResNet18 & Features + LR & Features + RF \\\\\n"
        "\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    print(s.round(3).to_string()); print(tt.round(4).to_string()); print(json.dumps(dec, indent=1))

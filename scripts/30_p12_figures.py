"""Phase 12 (D3c) figures.

1) d3c_snr_f1_grid(_p2): macro-F1 vs SNR (clean, 30, 20, 10 dB), one panel per perturbation type (+ AWGN D3b
   reference), one line per method (mean over 15 split-folds, band = ±1 SD); lr_tuned arm. P3 main, P2 supplementary.
2) d3c_rep_grid: one ictal segment (S001, fixed a priori), 10 dB, realization 0: rows clean + 4 types,
   columns band-passed signal + 5 image representations (from the cache).
Inputs: docs/results/d3c_noise_summary.csv, cache/. Outputs: docs/figures/d3c_*.{png,pdf} (300 dpi).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from eeg02.config import data_root, docs_root, load_config  # noqa: E402
from eeg02.data import load_signals, preprocess  # noqa: E402
from eeg02.noise import TYPES, perturbed_signal, type_subdir  # noqa: E402
from eeg02.phase9 import LABEL, METHODS  # noqa: E402

cfg = load_config()
DOCS = docs_root(cfg)
RES, FIG = DOCS / "results", DOCS / "figures"
COL = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))  # as Phase 9/11
MRK = dict(zip(METHODS, ["o", "s", "^", "D", "P", "X"]))
INK, INK2 = "#222222", "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
TLABEL = {"pink": "Pink (1/f)", "powerline": "50 Hz powerline", "emg_like": "EMG-like", "eog_like": "EOG-like",
          "awgn_ref": "White Gaussian (D3b, ref.)"}
SEG, SNR_IMG, S_IMG = "S001", 10, 0


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


# 1) SNR-F1 grid
summ = pd.read_csv(RES / "d3c_noise_summary.csv", dtype={"snr": str})
LV = ["clean", "30", "20", "10"]
for P, name in (("P3", "d3c_snr_f1_grid"), ("P2", "d3c_snr_f1_grid_p2")):
    s = summ[(summ.arm == "lr_tuned") & (summ.protocol == P)]
    cl = s[s.type == "clean"].set_index("method")
    kinds = [*TYPES, "awgn_ref"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(7.2, 2.4), sharey=True)
    for ax, kind in zip(axes, kinds):
        q = s[s.type == kind].set_index(["method", "snr"])
        for m in METHODS:
            mu = [cl.loc[m, "macro_f1_mean"]] + [q.loc[(m, v), "macro_f1_mean"] for v in LV[1:]]
            sd = [cl.loc[m, "macro_f1_std"]] + [q.loc[(m, v), "macro_f1_std"] for v in LV[1:]]
            mu, sd = np.array(mu), np.array(sd)
            ax.fill_between(range(4), mu - sd, mu + sd, color=COL[m], alpha=0.10, lw=0)
            ax.plot(range(4), mu, marker=MRK[m], ms=4, lw=1.6, color=COL[m], label=LABEL[m], mec="white", mew=0.6)
        ax.set_xticks(range(4), ["clean", "30", "20", "10"])
        ax.set_xlabel("SNR (dB)")
        ax.set_title(TLABEL[kind], fontsize=7.5)
    axes[0].set_ylabel(f"Macro-F1 ({P})")
    axes[0].set_ylim(0.2 if P == "P3" else 0.3, 1.0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)

# 2) representation grid for one ictal segment
root = data_root(cfg)
_, X = load_signals(cfg, [SEG], preprocessed=False)
x = X[0]
IMG = ["connectogram", "nvg", "hvg", "rp", "stft"]
rows = [("clean", "Clean")] + [(k, f"{TLABEL[k]}, {SNR_IMG} dB") for k in TYPES]
fig, axes = plt.subplots(len(rows), 1 + len(IMG), figsize=(7.2, 6.4),
                         gridspec_kw=dict(width_ratios=[2.2] + [1] * len(IMG)))
t = np.arange(len(x)) / cfg["data"]["fs"]
win = t < 4.0  # first 4 s of the band-passed signal
xc = preprocess(x, cfg)
lim = np.abs(xc[win]).max() * 2.2
for i, (kind, lab) in enumerate(rows):
    xs = xc if kind == "clean" else preprocess(perturbed_signal(SEG, x, kind, SNR_IMG, S_IMG), cfg)
    ax = axes[i, 0]
    ax.plot(t[win], xs[win], color="#1b64be", lw=0.5)
    ax.set_ylim(-lim, lim); ax.set_yticks([]); ax.grid(False)
    ax.set_ylabel(lab, fontsize=6.5)
    if i < len(rows) - 1:
        ax.set_xticks([])
    else:
        ax.set_xlabel("time (s)")
    sub = "clean" if kind == "clean" else type_subdir(kind, SNR_IMG, S_IMG)
    for j, m in enumerate(IMG, 1):
        a = axes[i, j]
        a.imshow(np.asarray(Image.open(root / "cache" / m / sub / f"{SEG}.png").convert("RGB")))
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
        if i == 0:
            a.set_title(LABEL[m].replace("+ResNet18", ""), fontsize=7)
axes[0, 0].set_title(f"{SEG} (ictal), band-passed, first 4 s", fontsize=7)
save(fig, "d3c_rep_grid")
print("figures written")

"""Phase 11 figures: reliability diagrams, learning curves, error by set.

Inputs: docs/results/{calibration, calibration_reliability, learning_curves, error_by_set}.csv (25_p11_stats.py).
Outputs: docs/figures/{reliability, learning_curves, learning_curves_p2, error_by_set}.{png,pdf}.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.phase9 import LABEL, METHODS  # noqa: E402

cfg = load_config()
DOCS = docs_root(cfg)
RES, FIG = DOCS / "results", DOCS / "figures"
COL = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))  # as Phase 9
MRK = dict(zip(METHODS, ["o", "s", "^", "D", "P", "X"]))
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK2 = "#222222", "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
MIN_BIN = 10
MIN_ACTIVE = 5  # learning curves: epochs with fewer runs still training are not drawn (CSV keeps them)


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


# 1) reliability diagrams: P3, lr_tuned; rows clean / 20 / 10 dB, columns methods
rel = pd.read_csv(RES / "calibration_reliability.csv", dtype={"condition": str})
cal = pd.read_csv(RES / "calibration.csv", dtype={"condition": str}).query("arm == 'lr_tuned' and protocol == 'P3'")
conds = [("clean", "clean"), ("20", "20 dB"), ("10", "10 dB")]
fig, axes = plt.subplots(3, 6, figsize=(7.2, 4.0), sharex=True, sharey=True)
for i, (c, cl) in enumerate(conds):
    for j, m in enumerate(METHODS):
        ax = axes[i, j]
        q = rel[(rel.method == m) & (rel.condition == c) & (rel.n >= MIN_BIN)]
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls="--")
        ax.plot(q.conf, q.acc, color=COL[m], lw=2, marker=MRK[m], ms=3.5, mec="white", mew=0.6)
        e = cal[(cal.method == m) & (cal.condition == c)].ece_mean.iloc[0]
        ax.text(0.04, 0.93, f"ECE {e:.3f}", transform=ax.transAxes, fontsize=6.5, va="top", color=INK)
        ax.set_xlim(0.3, 1.0); ax.set_ylim(0.0, 1.02)
        if i == 0:
            ax.set_title(LABEL[m], fontsize=7.5)
        if j == 0:
            ax.set_ylabel(f"{cl}\naccuracy", fontsize=7.5)
        if i == 2:
            ax.set_xlabel("confidence", fontsize=7.5)
save(fig, "reliability")

# 2) learning curves: median + IQR over runs active at each epoch
lc = pd.read_csv(RES / "learning_curves.csv")
for P, name in (("P3", "learning_curves"), ("P2", "learning_curves_p2")):
    d = lc[lc.protocol == P]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    panels = [("train_loss", "Training loss (weighted CE)"), ("val_loss", "Internal-validation loss"),
              ("val_macro_f1", "Internal-validation macro-F1"), (None, f"Runs still training (of 45); curves drawn while ≥ {MIN_ACTIVE}")]
    for ax, (col, title) in zip(axes.flat, panels):
        for m in METHODS:
            q = d[d.method == m].sort_values("epoch")
            if col is not None:
                q = q[q[f"{col}_n"] >= MIN_ACTIVE]
            if col is None:
                ax.plot(q.epoch, q.n_active, color=COL[m], lw=2, label=LABEL[m])
            else:
                ax.fill_between(q.epoch, q[f"{col}_q1"], q[f"{col}_q3"], color=COL[m], alpha=0.15, lw=0)
                ax.plot(q.epoch, q[f"{col}_median"], color=COL[m], lw=2, label=LABEL[m])
        ax.set_title(title, fontsize=8)
        if col in ("train_loss", "val_loss"):
            ax.set_yscale("log")
    axes[1, 0].set_xlabel("epoch"); axes[1, 1].set_xlabel("epoch")
    axes[1, 1].legend(frameon=False, fontsize=7, loc="upper right")
    save(fig, name)

# 3) error by set: P3, lr_tuned, clean and 10 dB heatmaps (set x method)
eb = pd.read_csv(RES / "error_by_set.csv", dtype={"snr": str}).query("protocol == 'P3'")
sets = ["Z", "O", "N", "F", "S"]
setlab = {"Z": "Z (healthy)", "O": "O (healthy)", "N": "N (interictal)", "F": "F (interictal)", "S": "S (ictal)"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (snr, title) in zip(axes, (("clean", "Clean"), ("10", "10 dB SNR"))):
    M = eb[eb.snr == snr].pivot(index="set", columns="method", values="error_rate").loc[sets, METHODS].to_numpy()
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(len(sets)):
        for j in range(len(METHODS)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(METHODS)), [LABEL[m] for m in METHODS], rotation=30, ha="right")
    ax.set_yticks(range(len(sets)), [setlab[s] for s in sets])
    ax.set_title(f"{title} (P3, error rate per set)", fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label("error rate", fontsize=7); cb.outline.set_visible(False)
fig.savefig(FIG / "error_by_set.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "error_by_set.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("figures written")

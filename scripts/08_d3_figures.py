"""Phase 5 (D3) figures.

d3_snr_f1.{png,pdf}: Macro-F1 vs SNR (4 methods, mean ± std over 15 runs; realizations averaged per run),
                     P3 and P2 side by side.
d3_noise_grid.{png,pdf}: one ictal segment (S001, a priori rule from Phase 2: lowest-numbered ictal segment)
                     x four SNR levels (clean, 30, 20, 10 dB; realization s=0) x four representations.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.noise import subdir  # noqa: E402

cfg = load_config()
root = data_root(cfg)
docs = docs_root(cfg)
fig_dir = docs / "figures"
fig_dir.mkdir(exist_ok=True)
METHODS = ["connectogram", "nvg", "hvg", "rp"]
NAMES = {"connectogram": "Connectogram", "nvg": "NVG", "hvg": "HVG", "rp": "RP"}
COLORS = {"connectogram": "#257de0", "nvg": "#f47230", "hvg": "#00b894", "rp": "#f2a600"}  # categorical slots 1-4
MARKERS = {"connectogram": "o", "nvg": "s", "hvg": "^", "rp": "D"}
LEVELS = ["clean", "30", "20", "10"]
XLAB = ["Clean", "30 dB", "20 dB", "10 dB"]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# --- SNR vs Macro-F1
s = pd.read_csv(docs / "results" / "d3_noise_summary.csv", dtype={"snr": str})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
x = np.arange(len(LEVELS))
for ax, P, title in zip(axes, ("P3", "P2"), ("P3 (Healthy / Interictal / Ictal)", "P2 (Interictal / Ictal)")):
    for j, m in enumerate(METHODS):
        g = s[(s.protocol == P) & (s.method == m)].set_index("snr").loc[LEVELS]
        off = (j - 1.5) * 0.06  # small dodge so error bars do not overlap
        ax.errorbar(x + off, g.macro_f1_mean, yerr=g.macro_f1_std, color=COLORS[m], marker=MARKERS[m], ms=5,
                    lw=2, capsize=2.5, elinewidth=1, label=NAMES[m])
    ax.set_xticks(x, XLAB)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Test-time noise level (SNR)")
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Macro-F1 (mean ± s.d., 15 runs)")
axes[1].legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(fig_dir / f"d3_snr_f1.{ext}", dpi=300)
plt.close(fig)

# --- Visual grid
SEG = "S001"
fig, ax = plt.subplots(4, 4, figsize=(7.2, 7.6))
for i, m in enumerate(METHODS):
    for j, lv in enumerate(LEVELS):
        sd = subdir(None) if lv == "clean" else subdir(int(lv), 0)
        ax[i, j].imshow(np.asarray(Image.open(root / "cache" / m / sd / f"{SEG}.png").convert("RGB")))
        ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
        if i == 0:
            ax[i, j].set_title(XLAB[j], fontsize=9)
        if j == 0:
            ax[i, j].set_ylabel(NAMES[m], fontsize=9)
fig.suptitle(f"Ictal segment {SEG} under additive white Gaussian noise (realization 0)", fontsize=9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(fig_dir / f"d3_noise_grid.{ext}", dpi=300)
print("figures written:", sorted(p.name for p in fig_dir.glob("d3_*")))

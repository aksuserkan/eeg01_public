"""Method overview figure for the paper: data/preprocessing -> four representations -> shared classifier.

Panels: (a) Bonn data and preprocessing; (b) Connectogram; (c) NVG; (d) HVG; (e) RP; (f) shared ResNet18
and evaluation. Each representation panel shows (top) how it is built on a short excerpt of a real segment,
(bottom-left) the native matrix of that excerpt/frame and (bottom-right) the final 224x224 network input of
the whole segment. The segments are the a priori examples of Fig. rep_examples (first file of each class:
Z001, N001, S001); no label or test result is used. Illustration only, no training or caching.

Output: docs/figures/methods_overview.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402

from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.data import crop, list_segments, load_raw, preprocess  # noqa: E402
from eeg02.reps import METHODS, connectogram  # noqa: E402
from eeg02.reps._visibility import adjacency  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "mathtext.fontset": "dejavusans"})

EXAMPLE = "S001"                     # whole-segment images (ictal example of Fig. rep_examples)
VG_START, VG_LEN = 1210, 36          # visibility-graph excerpt (samples of EXAMPLE)
RP_START, RP_LEN = 1000, 260         # recurrence excerpt
CLASS_COL = {"Healthy": "#3b75af", "Interictal": "#3a9a5b", "Ictal": "#c8453b"}
PANEL_FC, PANEL_EC = "#f6f6f6", "#9a9a9a"
W_IN, H_IN = 12.0, 9.6
GAMMA = 0.5                          # display-only brightness for the 224x224 inputs (stated in caption)


def panel(fig, x, y, w, h, title):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=fig.transFigure, fc=PANEL_FC, ec=PANEL_EC, lw=0.9, zorder=0))
    fig.text(x + 0.012, y + h - 0.012, title, ha="left", va="top", fontsize=10, fontweight="bold")


def arrow(fig, p0, p1, **kw):
    fig.add_artist(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=11,
                                   lw=1.1, color="#555555", **kw))


def clean(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def square_ax(fig, x, y, h):
    """Square axes of figure-height fraction h (width corrected for the figure aspect)."""
    return fig.add_axes([x, y, h * H_IN / W_IN, h])


def draw_visibility(ax, seg, kind):
    a = adjacency(seg, kind).tocoo()
    t = np.arange(seg.size)
    lo = seg.min() - 0.08 * np.ptp(seg)
    ax.vlines(t, lo, seg, color="#c4c4c4", lw=0.8, zorder=1)
    col = "#2f6fb0" if kind == "nvg" else "#c8453b"
    for i, j in zip(a.row, a.col):
        if i < j:
            if kind == "nvg":
                ax.plot([i, j], [seg[i], seg[j]], color=col, lw=0.8, alpha=0.75, zorder=2)
            else:
                h = min(seg[i], seg[j])
                ax.plot([i, j], [h, h], color=col, lw=0.8, alpha=0.75, zorder=2)
    ax.plot(t, seg, "o", ms=2.6, color="#222222", zorder=3)
    ax.set_ylim(lo, seg.max() + 0.08 * np.ptp(seg))
    ax.axis("off")
    return a


def main() -> None:
    cfg = load_config()
    docs = docs_root(cfg)
    segs = {sid: p for sid, _, p in list_segments(cfg)}
    n, fs = cfg["data"]["n_samples"], cfg["data"]["fs"]
    load = lambda sid: preprocess(crop(load_raw(segs[sid]), n), cfg)  # noqa: E731
    x = load(EXAMPLE)

    fig = plt.figure(figsize=(W_IN, H_IN))

    # ------------------------------------------------------------------ (a) data & preprocessing
    ay, ah = 0.755, 0.235
    panel(fig, 0.01, ay, 0.98, ah, "(a) Bonn data and preprocessing")
    sets = [("Z", "Healthy", "scalp, eyes open"), ("O", "Healthy", "scalp, eyes closed"),
            ("N", "Interictal", "intracranial"), ("F", "Interictal", "intracranial, epileptogenic zone"),
            ("S", "Ictal", "intracranial, seizure")]
    y0 = ay + ah - 0.05
    for k, (s, cls, desc) in enumerate(sets):
        yy = y0 - k * 0.029
        fig.add_artist(Rectangle((0.025, yy - 0.012), 0.022, 0.024, transform=fig.transFigure,
                                 fc=CLASS_COL[cls], ec="none"))
        fig.text(0.036, yy, s, ha="center", va="center", color="white", fontweight="bold")
        fig.text(0.053, yy, f"{cls}", va="center", color=CLASS_COL[cls], fontweight="bold")
        fig.text(0.112, yy, desc, va="center", fontsize=7.5, color="#444444")
    fig.text(0.025, ay + 0.012, "P3: Healthy / Interictal / Ictal (500 seg.)\nP2: Interictal / Ictal (N, F vs. S; 300 seg.)",
             va="bottom", fontsize=7.8, linespacing=1.4)

    axs = fig.add_axes([0.30, ay + 0.045, 0.36, ah - 0.075])
    t_show = 3.0
    m = int(t_show * fs)
    off = 0.0
    for sid, cls in [("S001", "Ictal"), ("N001", "Interictal"), ("Z001", "Healthy")]:
        s = load(sid)[:m]
        s = s / np.abs(s).max()
        axs.plot(np.arange(m) / fs, s + off, lw=0.7, color=CLASS_COL[cls])
        axs.text(-0.05, off, f"{sid}\n{cls}", ha="right", va="center", fontsize=7.5, color=CLASS_COL[cls])
        off += 2.3
    axs.set_xlim(0, t_show)
    axs.set_yticks([])
    axs.set_xlabel("time (s), first 3 s of 23.6 s; band-passed, scaled by peak", fontsize=7.5, labelpad=1)
    axs.tick_params(labelsize=7)
    for s_ in ("top", "right", "left"):
        axs.spines[s_].set_visible(False)
    axs.patch.set_alpha(0)

    bullets = ["500 single-channel segments (5 sets × 100), 23.6 s",
               "173.61 Hz; 4097 samples truncated to N = 4096",
               "Zero-phase Butterworth band-pass 0.5–85 Hz,\n   per segment, identical for all methods",
               "QC: SHA-256; near-duplicate groups (11 seg.)\n   kept in the same fold",
               "Every transform uses only the segment itself"]
    yy = ay + ah - 0.05
    for b in bullets:
        fig.text(0.695, yy, "•  " + b, va="top", fontsize=8)
        yy -= 0.034 if "\n" not in b else 0.048

    # ------------------------------------------------------------------ representation panels (b)-(e)
    ry, rh = 0.255, 0.455
    pw, gap = 0.2375, 0.0108
    xs = [0.01 + i * (pw + gap) for i in range(4)]
    titles = ["(b) Connectogram", "(c) Natural visibility graph", "(d) Horizontal visibility graph",
              "(e) Recurrence plot"]
    for px, ttl in zip(xs, titles):
        panel(fig, px, ry, pw, rh, ttl)
    # bus arrows a -> reps
    bus_y = ay - 0.022
    fig.add_artist(plt.Line2D([xs[0] + pw / 2, xs[3] + pw / 2], [bus_y, bus_y], transform=fig.transFigure,
                              color="#555555", lw=1.1))
    fig.add_artist(plt.Line2D([0.5, 0.5], [ay, bus_y], transform=fig.transFigure, color="#555555", lw=1.1))
    for px in xs:
        arrow(fig, (px + pw / 2, bus_y), (px + pw / 2, ry + rh + 0.002))

    top_y, top_h = ry + rh - 0.215, 0.17        # construction axes
    img_h = 0.105
    img_y = ry + 0.095
    lab_kw = dict(ha="center", va="top", fontsize=7.3, color="#333333")

    def bottom_pair(px, small, small_cmap, small_label, final_label):
        a1 = square_ax(fig, px + 0.018, img_y, img_h)
        a1.imshow(small, cmap=small_cmap, interpolation="nearest")
        clean(a1)
        a2 = square_ax(fig, px + pw - 0.018 - img_h * H_IN / W_IN, img_y, img_h)
        a2.imshow((METHODS[name].transform(x) / 255.0) ** GAMMA)
        clean(a2)
        x1 = px + 0.018 + img_h * H_IN / W_IN
        x2 = px + pw - 0.018 - img_h * H_IN / W_IN
        arrow(fig, (x1 + 0.006, img_y + img_h / 2), (x2 - 0.006, img_y + img_h / 2))
        fig.text(px + 0.018 + img_h * H_IN / W_IN / 2, img_y - 0.006, small_label, **lab_kw)
        fig.text(x2 + img_h * H_IN / W_IN / 2, img_y - 0.006, final_label, **lab_kw)

    def eqs(px, lines):
        yy = ry + 0.054
        for ln in lines:
            fig.text(px + 0.012, yy, ln, ha="left", va="top", fontsize=7.6)
            yy -= 0.0165

    # (b) Connectogram: quantized first frame, jump-1 transition matrix, final image
    name = "connectogram"
    px = xs[0]
    p = connectogram.DEFAULT
    S = 2 ** p["bit_depth"]
    q = connectogram.quantize(x, S)
    frames = sliding_window_view(q, p["win_length"])[::p["hop_length"]]
    fr = 20
    ax = fig.add_axes([px + 0.022, top_y, pw - 0.034, top_h])
    for lv in range(S + 1):
        ax.axhline(lv - 0.5, color="#dddddd", lw=0.5, zorder=0)
    ax.step(np.arange(p["win_length"]), frames[fr], where="mid", color="#222222", lw=0.8)
    ax.plot(np.arange(0, p["win_length"], 3), frames[fr][::3], "o", ms=2.2, color="#3a9a5b",
            label="nodes, jump 3")
    ax.set_ylim(-0.5, S - 0.5)
    ax.set_xlim(-1, p["win_length"])
    ax.set_yticks([0, 15]), ax.set_yticklabels(["0", "15"], fontsize=7)
    ax.set_xticks([0, 64, 127]), ax.tick_params(labelsize=7, length=2)
    ax.set_ylabel("level $q_n$", fontsize=7.5, labelpad=1)
    ax.set_xlabel(f"one frame f (W = 128 samples, hop 64)", fontsize=7.3, labelpad=1)
    ax.legend(loc="upper right", fontsize=6.8, frameon=False, handletextpad=0.2, borderpad=0.1)
    ax.patch.set_alpha(0)
    cnt = connectogram.layer_columns(frames[fr:fr + 1], 1, S, p["window_size"], p["neigh_diff_threshold"])
    bottom_pair(px, cnt.reshape(S, S), "Reds", "$A_f^{(1)}$: 16×16 transitions\n→ one 256-px column",
                "224×224×3 input\n(RGB = jumps 1, 3, 5)")
    eqs(px, [r"$q_n=\lfloor S\,(x_n+p)/2p\rfloor$,  $S=2^4=16$",
             r"links from $w=2$ preceding nodes, $\theta=-1$",
             r"63 frames × jumps {1,3,5} → 256×63×3"])

    # (c, d) visibility graphs
    seg = x[VG_START:VG_START + VG_LEN]
    for i, (name, form) in enumerate([
            ("nvg", [r"$a\!\sim\!b$ if $x_c < x_b+(x_a-x_b)\frac{t_b-t_c}{t_b-t_a}$",
                     r"all 4096 samples are nodes; undirected,",
                     r"unweighted (ts2vg); 4096² → area pooling"]),
            ("hvg", [r"$a\!\sim\!b$ if $x_a, x_b > x_c\;\; \forall\, a<c<b$",
                     r"all 4096 samples are nodes; undirected,",
                     r"unweighted (ts2vg); 4096² → area pooling"])]):
        px = xs[1 + i]
        ax = fig.add_axes([px + 0.012, top_y, pw - 0.024, top_h])
        a = draw_visibility(ax, seg, name)
        ax.text(0.0, -0.04, f"{VG_LEN}-sample excerpt of {EXAMPLE}", transform=ax.transAxes, fontsize=7.3,
                va="top", color="#333333")
        bottom_pair(px, a.toarray(), "Greys", f"adjacency of excerpt\n({VG_LEN}×{VG_LEN})",
                    "224×224 input\n(pooled 4096×4096)")
        eqs(px, form)

    # (e) recurrence plot
    name = "rp"
    px = xs[3]
    from eeg02.reps import rp
    seg = x[RP_START:RP_START + RP_LEN]
    v = rp.embed(seg, 3, 1)
    d = pdist(v)
    eps = np.quantile(d, 0.10)
    R = squareform(d) <= eps
    ax = fig.add_axes([px + 0.025, top_y, 0.12, top_h])
    ax.plot(v[:, 0], v[:, 1], color="#888888", lw=0.5)
    k = int(np.argmax(v[:, 0]))
    rec = np.where(R[k])[0]
    ax.plot(v[:, 0], v[:, 1], ".", ms=1.6, color="#555555")
    ax.plot(v[rec, 0], v[rec, 1], "o", ms=2.8, color="#c8453b", label="recurrences of $\\mathbf{v}_i$")
    ax.plot(v[k, 0], v[k, 1], "*", ms=8, color="#2f6fb0", label="$\\mathbf{v}_i$")
    ax.set_xlabel("$x_i$", fontsize=7.5, labelpad=1), ax.set_ylabel("$x_{i+1}$", fontsize=7.5, labelpad=1)
    ax.set_xticks([]), ax.set_yticks([])
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.8, frameon=False, handletextpad=0.2)
    ax.text(1.04, 0.0, f"delay embedding\n(2-D view of m = 3)\n{RP_LEN}-sample excerpt", transform=ax.transAxes,
            fontsize=7, va="bottom", color="#333333")
    ax.patch.set_alpha(0)
    bottom_pair(px, R, "Greys", f"RP of excerpt\n({RP_LEN - 2}×{RP_LEN - 2})", "224×224 input\n(pooled 4094×4094)")
    eqs(px, [r"$\mathbf{v}_i=(x_i,x_{i+1},x_{i+2})$,  $m=3$, $\tau=1$",
             r"$R_{ik}=\Theta(\varepsilon-\Vert\mathbf{v}_i-\mathbf{v}_k\Vert_2)$",
             r"$\varepsilon$ per segment: recurrence rate 10%"])

    # ------------------------------------------------------------------ (f) classifier & evaluation
    fy, fh = 0.01, 0.205
    panel(fig, 0.01, fy, 0.98, fh, "(f) Shared classifier and evaluation")
    for px in xs:
        arrow(fig, (px + pw / 2, ry - 0.001), (px + pw / 2, fy + fh + 0.002))
    blocks = [("224×224×3 image\nImageNet mean/std", "#9a9a9a"),
              ("ResNet18\nImageNet weights\nfull fine-tuning", "#3b75af"),
              ("dropout 0.25\n+ linear", "#e69f2b"),
              ("P3: Healthy / Interictal / Ictal\nP2: Interictal / Ictal", "#c8453b")]
    bx, bw, bh, by = 0.03, [0.105, 0.10, 0.08, 0.175], 0.085, fy + 0.055
    for (txt, col), w in zip(blocks, bw):
        fig.add_artist(FancyBboxPatch((bx, by), w, bh, boxstyle="round,pad=0,rounding_size=0.006",
                                      transform=fig.transFigure, fc=col, ec="none"))
        fig.text(bx + w / 2, by + bh / 2, txt, ha="center", va="center", color="white", fontsize=7.8,
                 fontweight="bold")
        if w is not bw[-1]:
            arrow(fig, (bx + w + 0.002, by + bh / 2), (bx + w + 0.016, by + bh / 2))
        bx += w + 0.018
    fig.text(0.03, fy + 0.022, "Same network, settings and (zero) tuning budget for all four representations",
             fontsize=7.8, color="#333333")
    bullets = ["AdamW (lr 1e-4, wd 1e-4), cosine + warm-up, batch 32, weighted CE, no augmentation",
               "≤ 60 epochs; early stopping (patience 10) on inner-validation macro-F1",
               "3 × stratified group 5-fold; splits frozen from raw data before any transform",
               "D1: accuracy, macro-F1, ictal recall (+ bal. acc., κ, AUC) · D2: computational cost",
               "D3: white noise on raw test signals only (30/20/10 dB); clean checkpoints"]
    yy = fy + fh - 0.045
    for b in bullets:
        fig.text(0.58, yy, "•  " + b, va="top", fontsize=7.8)
        yy -= 0.03

    for ext in ("png", "pdf"):
        fig.savefig(docs / "figures" / f"methods_overview.{ext}", dpi=300)
    print("saved", docs / "figures" / "methods_overview.pdf")


if __name__ == "__main__":
    main()

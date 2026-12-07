"""ResNet18 classifier figure for the paper (architecture as built in src/eeg02/train.py).

Top: stage-level pipeline with feature-map sizes for a 224x224x3 input (verified with a forward pass at run time).
Bottom: the two residual block types (identity shortcut; projection shortcut with stride 2) and the replaced head.
Output: docs/figures/resnet18.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torchvision
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from eeg02.config import docs_root, load_config  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "mathtext.fontset": "dejavusans"})
W_IN, H_IN = 12.0, 4.2
COL = {"in": "#9a9a9a", "stem": "#5b8fc7", "l1": "#3b75af", "l2": "#2f6497", "l3": "#24527e", "l4": "#1a3f63",
       "pool": "#3a9a5b", "head": "#e69f2b", "out": "#c8453b"}


def build(n_classes: int) -> nn.Module:
    m = torchvision.models.resnet18()
    m.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(m.fc.in_features, n_classes))
    return m


def shapes(m: nn.Module) -> dict:
    x = torch.zeros(1, 3, 224, 224)
    out = {}
    with torch.no_grad():
        x = m.relu(m.bn1(m.conv1(x))); out["conv1"] = tuple(x.shape[1:])
        x = m.maxpool(x); out["maxpool"] = tuple(x.shape[1:])
        for k in ("layer1", "layer2", "layer3", "layer4"):
            x = getattr(m, k)(x); out[k] = tuple(x.shape[1:])
        x = m.avgpool(x); out["avgpool"] = tuple(x.shape[1:])
    return out


def box(fig, x, y, w, h, txt, col, fc_txt="white", fs=7.8, bold=True):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                  transform=fig.transFigure, fc=col, ec="none"))
    fig.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=fc_txt, fontsize=fs,
             fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(fig, p0, p1, **kw):
    kw = {"color": "#555555", "lw": 1.0, **kw}
    fig.add_artist(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=10, **kw))


def main() -> None:
    cfg = load_config()
    docs = docs_root(cfg)
    m3, m2 = build(3), build(2)
    sh = shapes(m3)
    n3 = sum(p.numel() for p in m3.parameters())
    n2 = sum(p.numel() for p in m2.parameters())
    fmt = lambda s: f"{s[1]}×{s[2]}×{s[0]}"  # noqa: E731  (H×W×C)

    fig = plt.figure(figsize=(W_IN, H_IN))

    # ---------------------------------------------------------------- pipeline (top)
    stages = [
        ("input\nimage", "224×224×3", COL["in"], 1.00),
        ("conv 7×7, 64, /2\nBN, ReLU", fmt(sh["conv1"]), COL["stem"], 0.92),
        ("max pool\n3×3, /2", fmt(sh["maxpool"]), COL["stem"], 0.80),
        ("Stage 1\n2 × BasicBlock\n64 ch", fmt(sh["layer1"]), COL["l1"], 0.80),
        ("Stage 2\n2 × BasicBlock\n128 ch, /2", fmt(sh["layer2"]), COL["l2"], 0.66),
        ("Stage 3\n2 × BasicBlock\n256 ch, /2", fmt(sh["layer3"]), COL["l3"], 0.54),
        ("Stage 4\n2 × BasicBlock\n512 ch, /2", fmt(sh["layer4"]), COL["l4"], 0.44),
        ("global\naverage\npool", "512", COL["pool"], 0.38),
        ("dropout\n0.25", "512", COL["head"], 0.38),
        ("linear\n512→K", "K", COL["head"], 0.38),
        ("softmax\nP3: K=3\nP2: K=2", "", COL["out"], 0.38),
    ]
    widths = [0.060, 0.086, 0.062, 0.082, 0.082, 0.082, 0.082, 0.060, 0.055, 0.055, 0.062]
    gap = 0.0175
    x, yc, hmax = 0.012, 0.70, 0.36
    centers = []
    for (txt, size, col, hf), w in zip(stages, widths):
        h = hmax * hf
        box(fig, x, yc - h / 2, w, h, txt, col, fs=7.6)
        if size:
            fig.text(x + w / 2, yc - hmax / 2 - 0.02, size, ha="center", va="top", fontsize=7.6, color="#333333")
        centers.append((x, w))
        x += w + gap
    for (x0, w0), (x1, _) in zip(centers[:-1], centers[1:]):
        arrow(fig, (x0 + w0 + 0.001, yc), (x1 - 0.001, yc))
    fig.text(0.012, yc - hmax / 2 - 0.035, "", fontsize=7)
    # brackets: pretrained trunk vs new head
    def bracket(x0, x1, label, col):
        y = yc + hmax / 2 + 0.03
        fig.add_artist(plt.Line2D([x0, x0, x1, x1], [y - 0.015, y, y, y - 0.015], transform=fig.transFigure,
                                  color=col, lw=1.0))
        fig.text((x0 + x1) / 2, y + 0.012, label, ha="center", va="bottom", fontsize=8, color=col,
                 fontweight="bold")
    bracket(centers[1][0], centers[7][0] + centers[7][1],
            "ImageNet-pretrained ResNet18 trunk (all layers fine-tuned)", "#24527e")
    bracket(centers[8][0], centers[10][0] + centers[10][1], "new head (random init.)", "#b0700f")
    fig.text(0.012, yc - hmax / 2 - 0.085,
             "feature map size (H×W×C) for a 224×224×3 input;  /2 = stride 2;  "
             f"trainable parameters: {n3:,} (K = 3), {n2:,} (K = 2)".replace(",", " ").replace(")  ", "), "),
             fontsize=7.6, color="#333333")

    # ---------------------------------------------------------------- residual blocks (bottom)
    by, bh = 0.035, 0.105
    def block_row(x0, title, shortcut, stride):
        fig.text(x0, by + bh + 0.115, title, fontsize=8.5, fontweight="bold", va="bottom")
        items = [(f"3×3 conv{', /2' if stride else ''}\nBN, ReLU", COL["l2"]), ("3×3 conv\nBN", COL["l2"])]
        xx = x0 + 0.04
        ycb = by + bh / 2 + 0.03
        fig.text(x0, ycb, "$\\mathbf{x}$", fontsize=10, va="center")
        arrow(fig, (x0 + 0.012, ycb), (xx - 0.002, ycb))
        pos = []
        for t, c in items:
            box(fig, xx, ycb - bh / 2, 0.085, bh, t, c, fs=7.4)
            pos.append(xx)
            xx += 0.085 + 0.018
        arrow(fig, (pos[0] + 0.085 + 0.001, ycb), (pos[1] - 0.001, ycb))
        # sum node
        sx = xx + 0.004
        fig.text(sx, ycb, "⊕", fontsize=14, ha="center", va="center")
        arrow(fig, (pos[1] + 0.085 + 0.001, ycb), (sx - 0.008, ycb))
        arrow(fig, (sx + 0.009, ycb), (sx + 0.045, ycb))
        fig.text(sx + 0.048, ycb, "ReLU", fontsize=7.8, va="center")
        # shortcut path
        ys = ycb + bh / 2 + 0.045
        fig.add_artist(plt.Line2D([x0 + 0.022, x0 + 0.022, sx], [ycb, ys, ys], transform=fig.transFigure,
                                  color="#555555", lw=1.0))
        arrow(fig, (sx, ys), (sx, ycb + 0.022))
        fig.add_artist(FancyBboxPatch((x0 + 0.075, ys - 0.018), 0.12, 0.036, zorder=3,
                                      boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                      fc="#f2f2f2" if shortcut == "identity" else "#fde7c4", ec="#888888", lw=0.6))
        fig.text(x0 + 0.135, ys, "identity" if shortcut == "identity" else "1×1 conv, /2, BN",
                 ha="center", va="center", fontsize=7.4, zorder=4)
    block_row(0.012, "BasicBlock (identity shortcut)", "identity", False)
    block_row(0.345, "BasicBlock with downsampling (first block of stages 2–4)", "proj", True)
    fig.text(0.685, by + bh + 0.115, "Training (identical for all representations)", fontsize=8.5, fontweight="bold",
             va="bottom")
    notes = ["Input normalized with ImageNet mean/std",
             "AdamW (lr, wd 1e-4), warm-up + cosine, batch 32",
             "Class-weighted CE (weights from training part only)",
             "≤ 60 epochs; early stopping on inner-validation macro-F1",
             "No augmentation; AMP, deterministic mode"]
    yy = by + bh + 0.09
    for t in notes:
        fig.text(0.688, yy, "•  " + t, fontsize=7.6, va="top")
        yy -= 0.034

    for ext in ("png", "pdf"):
        fig.savefig(docs / "figures" / f"resnet18.{ext}", dpi=300)
    print(sh, n3, n2)


if __name__ == "__main__":
    main()

"""Baseline B2: 1D counterpart of ResNet18 on the raw (preprocessed, per-sample z-scored) signal.

Stem: Conv1d(1, 64, k=7, s=2, p=3) + BN + ReLU + MaxPool1d(k=3, s=2, p=1).
4 stages of BasicBlock1d [2, 2, 2, 2], channels 64/128/256/512, first-block strides 1/2/2/2, kernel 3.
Global average pooling (mean over time), Dropout(0.25), Linear(512, n_classes). Trained from scratch (no ImageNet
weights). Kaiming-normal conv init and zero-init of nothing (torchvision ResNet defaults).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BasicBlock1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.down = None
        if stride != 1 or c_in != c_out:
            self.down = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + idt)


class ResNet1d18(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.25, layers=(2, 2, 2, 2), widths=(64, 128, 256, 512),
                 stem_kernel: int = 7):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, widths[0], stem_kernel, 2, stem_kernel // 2, bias=False), nn.BatchNorm1d(widths[0]),
                                  nn.ReLU(inplace=True), nn.MaxPool1d(3, 2, 1))
        blocks, c = [], widths[0]
        for i, (n, w) in enumerate(zip(layers, widths)):
            for b in range(n):
                blocks.append(BasicBlock1d(c, w, (1 if i == 0 else 2) if b == 0 else 1))
                c = w
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, n_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):                      # x: [B, 1, 4096]
        h = self.blocks(self.stem(x))
        return self.fc(h.mean(dim=-1))         # global average pooling (deterministic backward)


def zscore(x: np.ndarray) -> np.ndarray:
    """Per-sample z-score along the last axis (constant segment -> zeros)."""
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(-1, keepdims=True)
    sd = x.std(-1, keepdims=True)
    return np.divide(x - mu, sd, out=np.zeros_like(x), where=sd > 0)


def build_resnet1d(n_classes: int, dropout: float, stem_kernel: int = 7) -> nn.Module:
    return ResNet1d18(n_classes, dropout, stem_kernel=stem_kernel)


def signal_tensor(X: np.ndarray) -> torch.Tensor:
    """[n, 4096] preprocessed signals -> float32 [n, 1, 4096], per-sample z-scored."""
    return torch.from_numpy(zscore(X).astype(np.float32))[:, None, :].contiguous()

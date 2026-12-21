"""D1 metrikleri: koşu başına ve OOF karışıklık matrisleri."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob_pos: np.ndarray | None, protocol: str) -> dict:
    ictal = 2 if protocol == "P3" else 1
    labels = list(range(ictal + 1))
    m = dict(
        accuracy=accuracy_score(y_true, y_pred),
        macro_f1=f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        ictal_recall=recall_score(y_true, y_pred, labels=[ictal], average=None, zero_division=0)[0],
        ictal_precision=precision_score(y_true, y_pred, labels=[ictal], average=None, zero_division=0)[0],
        balanced_acc=balanced_accuracy_score(y_true, y_pred),
        kappa=cohen_kappa_score(y_true, y_pred),
        roc_auc=np.nan,
    )
    if protocol == "P2" and y_prob_pos is not None and len(np.unique(y_true)) == 2:
        m["roc_auc"] = roc_auc_score(y_true, y_prob_pos)
    return m


def summarize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """protocol × method: 15 değerin ortalama ± std (ddof=1)."""
    g = df.groupby(["protocol", "method"])
    out = g[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_runs"] = g.size()
    return out.reset_index()


def oof_confusion(df_pred: pd.DataFrame, n_classes: int) -> np.ndarray:
    return confusion_matrix(df_pred["y_true"], df_pred["y_pred"], labels=list(range(n_classes)))

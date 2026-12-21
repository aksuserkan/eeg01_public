"""Phase 15: CHB-MIT inputs, fold indices, training (train_only: test never loaded) and deferred test prediction.

Runs: runs/CHB/{method}_{cid}/fold{k}_t{t}. c0 = frozen Bonn representation; arm `bonn_frozen` = c0, t in {0,1,2};
arm `chb_tuned` = selected candidate (search t = 0, final t in {1, 2}). Training seed 42 + 100 t + fold.
Image cache: cache/chb/{method}_{cid}/{win}.png; signals: chbmit/pre.npy (Bonn-preprocessed) / raw.npy (c6).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score

from . import chb
from . import phase13 as p13
from .config import data_root
from .train import (build_model, class_weights, git_info, lr_at, predict, seed_all, to_input, weighted_nll)

N_CLASSES = 2


def run_dir(cfg: dict, method: str, cid: str, fold: int, t: int) -> Path:
    return data_root(cfg) / "runs" / "CHB" / f"{method}_{cid}" / f"fold{fold}_t{t}"


def cache_dir(cfg: dict, method: str, cid: str) -> Path:
    return data_root(cfg) / "cache" / "chb" / f"{method}_{cid}"


def train_seed(t: int, fold: int) -> int:
    return 42 + 100 * t + fold


@lru_cache(maxsize=1)
def _windows_cached(root: str) -> pd.DataFrame:
    return pd.read_csv(Path(root) / "windows.csv.gz", keep_default_na=False)


def windows(cfg: dict) -> pd.DataFrame:
    return _windows_cached(str(chb.chb_root(cfg)))


def folds(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(chb.chb_root(cfg) / "splits" / "group5.csv")


def fold_indices(cfg: dict, fold: int) -> dict[str, np.ndarray]:
    """train / val: sampled task windows (all ictal + 5x non-ictal, equal per group, seeded); test: every non-flat
    window of the test groups (task windows for window metrics; boundary / peri-ictal for event scoring only).
    Written once to chbmit/splits/fold{k}_indices.json and re-checked on later calls."""
    C = cfg["chbmit"]
    win, ft = windows(cfg), folds(cfg)
    rm = chb.roles(ft, fold)
    w = win[win.label != chb.FLAT]
    role = w.patient_group_id.map(rm)
    task = w[w.task_label >= 0]
    trole = role.loc[task.index]
    out = dict(train=chb.sample_role(task[trole == "train"], C["nonictal_ratio"], 42 + fold),
               val=chb.sample_role(task[trole == "val"], C["nonictal_ratio"], 42 + 500 + fold),
               test=w.index[role == "test"].to_numpy())
    chb.assert_no_group_leak(win, ft, fold, out)
    f = chb.chb_root(cfg) / "splits" / f"fold{fold}_indices.json"
    js = {k: v.tolist() for k, v in out.items()}
    if f.exists():
        assert json.loads(f.read_text()) == js, f"fold {fold}: indices differ from the frozen file"
    else:
        f.write_text(json.dumps(js))
    return out


# ------------------------------------------------------------------------------------------ inputs
_MM: dict[str, np.ndarray] = {}


def signals(cfg: dict, kind: str) -> np.ndarray:
    if kind not in _MM:
        _MM[kind] = np.load(chb.chb_root(cfg) / f"{kind}.npy", mmap_mode="r")
    return _MM[kind]


def image_of(method: str, cid: str, x_pre: np.ndarray, x_raw: np.ndarray) -> np.ndarray:
    """c0 = the frozen Bonn transform (identical code path as the Bonn cache); c1-c6 = Phase 13 candidates."""
    if cid == "c0":
        from .reps import transform
        return transform(method, x_pre.astype(np.float64))
    x = x_pre if p13.params(method, cid)["filter"] else x_raw
    return p13.transform(method, cid, x.astype(np.float64))


def load_images(cfg: dict, method: str, cid: str, idx: np.ndarray) -> torch.Tensor:
    base = cache_dir(cfg, method, cid)
    arr = np.stack([np.asarray(Image.open(base / f"{i}.png").convert("RGB")) for i in idx])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def load_signal(cfg: dict, cid: str, idx: np.ndarray) -> torch.Tensor:
    from .models_1d import signal_tensor
    spec = p13.params("resnet1d", cid)
    X = np.asarray(signals(cfg, "pre" if spec["filter"] else "raw")[np.sort(idx)], dtype=np.float64)
    order = np.argsort(np.argsort(idx))           # memmap read in sorted order, then back to idx order
    X = X[order]
    if spec["norm"] == "maxabs":
        return torch.from_numpy(p13.maxabs(X).astype(np.float32))[:, None, :].contiguous()
    return signal_tensor(X)


def load_inputs(cfg: dict, method: str, cid: str, idx: np.ndarray) -> torch.Tensor:
    return load_signal(cfg, cid, idx) if method == "resnet1d" else load_images(cfg, method, cid, idx)


def build_net(method: str, cid: str, dropout: float, pretrained: bool = True) -> nn.Module:
    if method == "resnet1d":
        from .models_1d import build_resnet1d
        return build_resnet1d(N_CLASSES, dropout, p13.params("resnet1d", cid)["stem_kernel"])
    return build_model(N_CLASSES, dropout, pretrained)


def prep_fn(method: str):
    return (lambda x: x.float()) if method == "resnet1d" else to_input


# ------------------------------------------------------------------------------------------ training
def run(cfg: dict, method: str, cid: str, fold: int, t: int, max_epochs: int | None = None) -> dict:
    """Train on the fold's sampled train windows, early-stop on the sampled inner-val windows. Test NOT loaded."""
    tc, lr = cfg["train"], float(cfg["chbmit"]["lr"][method])
    d = run_dir(cfg, method, cid, fold, t)
    if (d / "TRAINED").exists():
        return json.loads((d / "summary.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    idx = fold_indices(cfg, fold)
    win = windows(cfg)
    y = {k: win.loc[idx[k], "task_label"].to_numpy().astype(int) for k in ("train", "val")}
    assert set(np.unique(y["train"])) == {0, 1} and set(np.unique(y["val"])) == {0, 1}
    seed = train_seed(t, fold)
    seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gi = git_info(cfg)
    if gi["dirty"]:
        print("WARNING: uncommitted changes; commit hash shows HEAD only", file=sys.stderr)
    (d / "config.json").write_text(json.dumps(dict(cfg=cfg, method=method, cid=cid, params=p13.params(method, cid),
                                                    fold=fold, t=t, train_seed=seed, lr=lr, git=gi,
                                                    torch=torch.__version__, argv=sys.argv), indent=1, default=str))
    shutil.copy(Path(cfg["paths"]["code_root"]) / "configs" / "common.yaml", d / "common.yaml")
    X = {k: load_inputs(cfg, method, cid, idx[k]) for k in ("train", "val")}
    prep = prep_fn(method)
    Xtr = X["train"].to(dev)
    ytr = torch.from_numpy(y["train"]).to(dev)
    model = build_net(method, cid, tc["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    cw = class_weights(y["train"], N_CLASSES)
    crit = nn.CrossEntropyLoss(weight=cw.to(dev))
    bs, n = tc["batch_size"], len(Xtr)
    spe = int(np.ceil(n / bs))
    E = max_epochs or tc["max_epochs"]
    total = E * spe
    gen = torch.Generator().manual_seed(seed)
    log, best_f1, best_ep, best_vloss, bad, step = [], -1.0, -1, np.inf, 0, 0
    t_run = time.perf_counter()
    for ep in range(E):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        tl = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                step += 1
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step, spe, tc["warmup_epochs"], total, lr)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = crit(model(prep(Xtr[b])).float(), ytr[b])
            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch {ep}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(b)
            step += 1
        pv = predict(model, X["val"], dev, prep=prep)
        vf1 = f1_score(y["val"], pv.argmax(1), average="macro")
        vloss = weighted_nll(pv, y["val"], cw.numpy())
        log.append(dict(epoch=ep, train_loss=tl / n, val_macro_f1=vf1, val_loss=vloss,
                        epoch_sec=time.perf_counter() - t0))
        if vf1 > best_f1:
            best_f1, best_ep, best_vloss, bad = vf1, ep, vloss, 0
            torch.save(model.state_dict(), d / "best.pt")
        else:
            bad += 1
            if bad >= tc["early_stopping_patience"]:
                break
    pd.DataFrame(log).to_csv(d / "log.csv", index=False)
    summ = dict(method=method, cid=cid, fold=fold, t=t, lr=lr, train_seed=seed, best_epoch=best_ep,
                n_epochs_run=len(log), best_val_macro_f1=float(best_f1), best_val_loss=float(best_vloss),
                total_train_sec=time.perf_counter() - t_run, n_train=n, n_val=len(X["val"]),
                n_train_ictal=int(y["train"].sum()), n_val_ictal=int(y["val"].sum()),
                commit=gi["commit"], dirty=gi["dirty"])
    (d / "summary.json").write_text(json.dumps(summ, indent=1))
    os.sync()                     # crash safety: checkpoint, log and summary on disk before the marker
    (d / "TRAINED").write_text("ok\n")
    os.sync()
    return summ


def load_model(cfg: dict, method: str, cid: str, fold: int, t: int, dev) -> nn.Module:
    d = run_dir(cfg, method, cid, fold, t)
    assert (d / "TRAINED").exists(), f"not trained: {d}"
    m = build_net(method, cid, cfg["train"]["dropout"], pretrained=False).to(dev)
    m.load_state_dict(torch.load(d / "best.pt", map_location=dev))
    return m.eval()

"""D1 eğitimi: ResNet18 (ImageNet) tam fine-tune. Bir (protokol, yöntem, tekrar, fold) = bir çalıştırma."""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score

from .config import data_root
from .splits import assert_no_leak, load_split

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def run_dir(cfg: dict, protocol: str, method: str, rep: int, fold: int) -> Path:
    return data_root(cfg) / "runs" / protocol / method / f"rep{rep}_fold{fold}"


def is_done(d: Path) -> bool:
    return (d / "DONE").exists()


def git_info(cfg: dict) -> dict:
    root = cfg["paths"]["code_root"]
    h = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    return dict(commit=h, dirty=bool(dirty))


def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


_IMG_CACHE: dict[tuple[str, str], np.ndarray] = {}


def load_images(cfg: dict, method: str, seg_ids: list[str], subdir: str = "clean") -> torch.Tensor:
    """uint8 [n,3,224,224] (CPU). PNG'ler yöntem bazında bellekte tutulur."""
    base = data_root(cfg) / "cache" / method / subdir
    arr = np.stack([np.asarray(Image.open(base / f"{s}.png").convert("RGB")) for s in seg_ids])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def to_input(xb_u8: torch.Tensor) -> torch.Tensor:
    x = xb_u8.float() / 255.0
    m = torch.tensor(IMNET_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMNET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def build_model(n_classes: int, dropout: float, pretrained: bool = True) -> nn.Module:
    import torchvision
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, n_classes))
    return m


def class_weights(y_train: np.ndarray, n_classes: int) -> torch.Tensor:
    """Yalnız eğitim fold'undan: n / (K * n_c)."""
    cnt = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    return torch.tensor(len(y_train) / (n_classes * cnt), dtype=torch.float32)


def lr_at(step: int, steps_per_epoch: int, warmup_epochs: int, total_steps: int, base_lr: float) -> float:
    w = warmup_epochs * steps_per_epoch
    if step < w:
        return base_lr * (step + 1) / w
    p = (step - w) / max(1, total_steps - w)
    return 0.5 * base_lr * (1 + np.cos(np.pi * p))


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, device, bs: int = 100) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = to_input(X[i:i + bs].to(device, non_blocking=True))
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            lg = model(xb)
        out.append(F.softmax(lg.float(), 1).cpu().numpy())
    return np.concatenate(out)


def run_fold(cfg: dict, protocol: str, method: str, rep: int, fold: int, force: bool = False,
             max_epochs: int | None = None) -> dict:
    tc = cfg["train"]
    d = run_dir(cfg, protocol, method, rep, fold)
    if is_done(d) and not force:
        return json.loads((d / "summary.json").read_text())
    d.mkdir(parents=True, exist_ok=True)

    sp = load_split(cfg, protocol, rep, fold)
    assert_no_leak(sp)  # train/val/test seg_id kesişimi boş
    ycol = {"P3": "class3", "P2": "class2"}[protocol]
    meta = pd.read_csv(data_root(cfg) / "bonn" / "meta.csv").set_index("seg_id")
    y = {k: meta.loc[sp[k], ycol].astype(int).to_numpy() for k in ("train", "val", "test")}
    n_classes = int(max(y["train"].max(), y["val"].max(), y["test"].max())) + 1

    seed = tc["seed_base"] + rep
    seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gi = git_info(cfg)
    if gi["dirty"]:
        print("UYARI: commit edilmemiş değişiklik var; hash yalnızca HEAD'i gösterir", file=sys.stderr)
    (d / "config.json").write_text(json.dumps(dict(cfg=cfg, protocol=protocol, method=method, rep=rep, fold=fold,
                                                    train_seed=seed, split_seed=sp["split_seed"], git=gi,
                                                    torch=torch.__version__, argv=sys.argv), indent=1, default=str))
    shutil.copy(Path(cfg["paths"]["code_root"]) / "configs" / "common.yaml", d / "common.yaml")

    X = {k: load_images(cfg, method, sp[k]) for k in ("train", "val", "test")}
    Xtr_gpu = X["train"].to(dev)
    ytr = torch.from_numpy(y["train"]).to(dev)
    model = build_model(n_classes, tc["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    crit = nn.CrossEntropyLoss(weight=class_weights(y["train"], n_classes).to(dev))
    bs = tc["batch_size"]
    n = len(Xtr_gpu)
    spe = int(np.ceil(n / bs))
    E = max_epochs or tc["max_epochs"]
    total = E * spe
    gen = torch.Generator().manual_seed(seed)

    log, best_f1, best_ep, bad, step = [], -1.0, -1, 0, 0
    t_run = time.perf_counter()
    for ep in range(E):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        tl = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:  # BatchNorm tek örnekte çöker; tek artık örnek atlanır
                step += 1
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step, spe, tc["warmup_epochs"], total, tc["lr"])
            xb = to_input(Xtr_gpu[idx])
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = crit(model(xb).float(), ytr[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch {ep}, step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(idx)
            step += 1
        pv = predict(model, X["val"], dev)
        vf1 = f1_score(y["val"], pv.argmax(1), average="macro")
        vacc = float((pv.argmax(1) == y["val"]).mean())
        log.append(dict(epoch=ep, train_loss=tl / n, val_macro_f1=vf1, val_acc=vacc, epoch_sec=time.perf_counter() - t0))
        if vf1 > best_f1:
            best_f1, best_ep, bad = vf1, ep, 0
            torch.save(model.state_dict(), d / "best.pt")
        else:
            bad += 1
            if bad >= tc["early_stopping_patience"]:
                break
    total_sec = time.perf_counter() - t_run
    pd.DataFrame(log).to_csv(d / "log.csv", index=False)

    # Test fold'u yalnız burada, bir kez: en iyi (iç val) checkpoint ile son tahmin.
    model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
    pt = predict(model, X["test"], dev)
    pos = pt[:, -1]  # P2: Ictal olasılığı; P3: Ictal (sınıf 2) olasılığı
    oof = pd.DataFrame(dict(seg_id=sp["test"], y_true=y["test"], y_prob=pos, y_pred=pt.argmax(1)))
    for c in range(n_classes):
        oof[f"prob_{c}"] = pt[:, c]
    oof.to_csv(d / "oof_pred.csv", index=False)

    summ = dict(protocol=protocol, method=method, rep=rep, fold=fold, train_seed=seed, best_epoch=best_ep,
                stop_epoch=len(log) - 1, n_epochs_run=len(log), best_val_macro_f1=best_f1,
                total_train_sec=total_sec, mean_epoch_sec=float(np.mean([r["epoch_sec"] for r in log])),
                n_train=n, n_val=len(X["val"]), n_test=len(X["test"]), commit=gi["commit"], dirty=gi["dirty"])
    (d / "summary.json").write_text(json.dumps(summ, indent=1))
    (d / "DONE").write_text("ok\n")
    return summ

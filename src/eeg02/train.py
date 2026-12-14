"""D1 eğitimi: ResNet18 (ImageNet) tam fine-tune. Bir (protokol, yöntem, tekrar, fold) = bir çalıştırma.

Faz 9 genişlemesi: lr ızgarası ve eğitim tohumu t (dizin `{method}[_lr{lr}]/rep{r}_fold{k}[_t{t}]`, tohum
42 + r + 100 t; lr = 1e-4 ve t = 0 mevcut D1 dizinleriyle aynıdır), 1D-ResNet (ham sinyal) yolu, epoch başına val
loss, ve test tahmininin lr seçiminden SONRA ayrı adımda yapılması (`train_only` -> `predict_test`).
"""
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


SIGNAL_METHODS = {"resnet1d"}   # ham sinyal girdili yöntemler; diğerleri PNG önbelleğinden görüntü


AUG_SUFFIX = "_noiseaug"   # Faz 14 B: aynı yöntem, eğitim fold'una çevrimiçi gürültü (önbellek/model = taban yöntem)


def base_method(method: str) -> str:
    return method.removesuffix(AUG_SUFFIX)


def _net_method(method: str) -> str:
    """Ağ/girdi türünü belirleyen ad: '_noiseaug' soneki, 'lp40_' ve 'effb0_' önekleri atılır."""
    from .backbone import cache_method
    from .lp40 import PREFIX
    return cache_method(base_method(method)).removeprefix(PREFIX)


def is_signal(method: str) -> bool:
    """'resnet1d' ya da Faz 13 varyantı 'p13_resnet1d_cX' (Faz 14 '_noiseaug' soneki yok sayılır)."""
    from .phase13 import is_signal_method
    return is_signal_method(_net_method(method))
LR_GRID = (1e-4, 3e-4, 1e-3)


def lr_tag(lr: float) -> str:
    return f"{lr:.0e}"            # 1e-04, 3e-04, 1e-03


def run_dir(cfg: dict, protocol: str, method: str, rep: int, fold: int, lr: float | None = None, t: int = 0) -> Path:
    """lr None ya da cfg lr'si (1e-4) ise sonek yok; t = 0 ise sonek yok (mevcut D1 koşuları)."""
    name = method if lr is None or np.isclose(lr, cfg["train"]["lr"]) else f"{method}_lr{lr_tag(lr)}"
    leaf = f"rep{rep}_fold{fold}" + (f"_t{t}" if t else "")
    return data_root(cfg) / "runs" / protocol / name / leaf


def train_seed(cfg: dict, rep: int, t: int = 0) -> int:
    return cfg["train"]["seed_base"] + rep + 100 * t


def is_done(d: Path) -> bool:
    return (d / "DONE").exists()


def is_trained(d: Path) -> bool:
    return (d / "TRAINED").exists() or is_done(d)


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


_IMG_CACHE: dict[tuple[str, str, str], np.ndarray] = {}
_SIG_CACHE: dict[tuple[str, str], np.ndarray] = {}


def load_images(cfg: dict, method: str, seg_ids: list[str], subdir: str = "clean") -> torch.Tensor:
    """uint8 [n,3,224,224] (CPU). PNG'ler (yöntem, alt dizin, seg_id) bazında bellekte tutulur."""
    base = data_root(cfg) / "cache" / method / subdir
    arr = []
    for s in seg_ids:
        key = (method, subdir, s)
        if key not in _IMG_CACHE:
            _IMG_CACHE[key] = np.asarray(Image.open(base / f"{s}.png").convert("RGB"))
        arr.append(_IMG_CACHE[key])
    return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous()


def load_signal_inputs(cfg: dict, seg_ids: list[str], subdir: str = "clean", spec: dict | None = None) -> torch.Tensor:
    """float32 [n,1,4096]: (gürültü ->) ön işleme -> örnek başına z-skor. subdir: 'clean', 'snr{db}_s{s}' (AWGN) ya da '{type}_snr{db}_s{s}'.
    spec (Faz 13): filter (False -> ham kırpılmış sinyal, yalnız 'clean'), norm ('z' | 'maxabs')."""
    from .data import load_signals, preprocess
    from .models_1d import signal_tensor
    from .noise import parse_subdir, perturbed_signal
    from .phase13 import DEFAULT_SIGNAL, maxabs
    spec = {**DEFAULT_SIGNAL, **(spec or {})}
    if not spec["filter"]:
        assert subdir == "clean", "unfiltered input is defined for clean data only"
        subdir = "clean_nofilter"
    missing = [s for s in seg_ids if (subdir, s) not in _SIG_CACHE]
    if missing:
        if subdir in ("clean", "clean_nofilter"):
            _, X = load_signals(cfg, missing, preprocessed=subdir == "clean")
        else:
            kind, db, real = parse_subdir(subdir)
            _, R = load_signals(cfg, missing, preprocessed=False)
            X = np.stack([preprocess(perturbed_signal(s, r, kind, db, real), cfg) for s, r in zip(missing, R)])
        for s, x in zip(missing, X):
            _SIG_CACHE[(subdir, s)] = x
    X = np.stack([_SIG_CACHE[(subdir, s)] for s in seg_ids])
    if spec["norm"] == "maxabs":
        return torch.from_numpy(maxabs(X).astype(np.float32))[:, None, :].contiguous()
    assert spec["norm"] == "z"
    return signal_tensor(X)


def load_inputs(cfg: dict, method: str, seg_ids: list[str], subdir: str = "clean") -> torch.Tensor:
    from .lp40 import is_lp40, lp40_cfg
    method = base_method(method)
    if is_signal(method) and is_lp40(method):
        from .data import load_signals
        from .models_1d import signal_tensor
        assert subdir == "clean", "lp40 is defined for clean data only"
        missing = [s for s in seg_ids if ("lp40", s) not in _SIG_CACHE]
        if missing:
            _SIG_CACHE.update({("lp40", s): x for s, x in zip(*load_signals(lp40_cfg(cfg), missing, preprocessed=True))})
        return signal_tensor(np.stack([_SIG_CACHE[("lp40", s)] for s in seg_ids]))
    if is_signal(method):
        from .phase13 import signal_spec
        return load_signal_inputs(cfg, seg_ids, subdir, signal_spec(method))
    from .backbone import cache_method
    return load_images(cfg, cache_method(method), seg_ids, subdir)   # 'effb0_x' -> cache/x (yalnız ağ farklı)


def to_input(xb_u8: torch.Tensor) -> torch.Tensor:
    x = xb_u8.float() / 255.0
    m = torch.tensor(IMNET_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMNET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def prep_fn(method: str):
    """Ağa girdi dönüşümü: görüntüler için ImageNet normalizasyonu, sinyal için kimlik (z-skor yüklemede)."""
    return (lambda x: x.float()) if is_signal(method) else to_input


def build_net(method: str, n_classes: int, dropout: float, pretrained: bool = True) -> nn.Module:
    from .backbone import build_efficientnet_b0, is_effb0
    if is_effb0(base_method(method)):
        _net_method(method)   # yalnız görüntü yöntemleri (assert)
        return build_efficientnet_b0(n_classes, dropout, pretrained)
    method = _net_method(method)
    if is_signal(method):
        from .models_1d import build_resnet1d
        from .phase13 import signal_spec
        return build_resnet1d(n_classes, dropout, signal_spec(method)["stem_kernel"])   # sıfırdan; ImageNet yok
    return build_model(n_classes, dropout, pretrained)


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


def weighted_nll(prob: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """nn.CrossEntropyLoss(weight=w) ile aynı ağırlıklı ortalama, softmax olasılıklarından."""
    nll = -np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, None))
    return float((w[y] * nll).sum() / w[y].sum())


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, device, bs: int = 100, prep=to_input) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = prep(X[i:i + bs].to(device, non_blocking=True))
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            lg = model(xb)
        out.append(F.softmax(lg.float(), 1).cpu().numpy())
    return np.concatenate(out)


def _labels(cfg: dict, protocol: str, sp: dict) -> tuple[dict, int]:
    ycol = {"P3": "class3", "P2": "class2"}[protocol]
    meta = pd.read_csv(data_root(cfg) / "bonn" / "meta.csv").set_index("seg_id")
    y = {k: meta.loc[sp[k], ycol].astype(int).to_numpy() for k in ("train", "val", "test")}
    return y, int(max(y["train"].max(), y["val"].max(), y["test"].max())) + 1


def run_fold(cfg: dict, protocol: str, method: str, rep: int, fold: int, force: bool = False,
             max_epochs: int | None = None, lr: float | None = None, t: int = 0, train_only: bool = False,
             out_dir: Path | None = None, epoch_aug=None) -> dict:
    """Bir koşu. train_only=True: yalnız eğitim + iç val (test YÜKLENMEZ); test tahmini sonra `predict_test` ile.
    train_only=False: mevcut D1 davranışı (eğitimden hemen sonra test tahmini).
    epoch_aug (Faz 14 B): callable(epoch, train_seg_ids) -> (positions, tensor) | None; yalnız eğitim girdilerinin
    o epoch'luk kopyasındaki satırları değiştirir (val/test temiz önbellekten)."""
    tc = cfg["train"]
    lr = tc["lr"] if lr is None else float(lr)
    d = out_dir or run_dir(cfg, protocol, method, rep, fold, lr, t)
    done = is_trained(d) if train_only else is_done(d)
    if done and not force:
        return json.loads((d / "summary.json").read_text())
    d.mkdir(parents=True, exist_ok=True)

    sp = load_split(cfg, protocol, rep, fold)
    assert_no_leak(sp)  # train/val/test seg_id kesişimi boş
    y, n_classes = _labels(cfg, protocol, sp)

    seed = train_seed(cfg, rep, t)
    seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gi = git_info(cfg)
    if gi["dirty"]:
        print("UYARI: commit edilmemiş değişiklik var; hash yalnızca HEAD'i gösterir", file=sys.stderr)
    (d / "config.json").write_text(json.dumps(dict(cfg=cfg, protocol=protocol, method=method, rep=rep, fold=fold,
                                                    lr=lr, train_seed_index=t, train_seed=seed,
                                                    split_seed=sp["split_seed"], git=gi, train_only=train_only,
                                                    torch=torch.__version__, argv=sys.argv), indent=1, default=str))
    shutil.copy(Path(cfg["paths"]["code_root"]) / "configs" / "common.yaml", d / "common.yaml")

    parts = ("train", "val") if train_only else ("train", "val", "test")
    X = {k: load_inputs(cfg, method, sp[k]) for k in parts}
    prep = prep_fn(method)
    Xtr_gpu = X["train"].to(dev)
    ytr = torch.from_numpy(y["train"]).to(dev)
    model = build_net(method, n_classes, tc["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    cw = class_weights(y["train"], n_classes)
    crit = nn.CrossEntropyLoss(weight=cw.to(dev))
    bs = tc["batch_size"]
    n = len(Xtr_gpu)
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
        Xtr_ep = Xtr_gpu
        if epoch_aug is not None:
            a = epoch_aug(ep, sp["train"])
            if a is not None:
                pos, xa = a
                Xtr_ep = Xtr_gpu.clone()
                Xtr_ep[torch.as_tensor(pos, device=dev)] = xa.to(dev, dtype=Xtr_ep.dtype)
        tl = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:  # BatchNorm tek örnekte çöker; tek artık örnek atlanır
                step += 1
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step, spe, tc["warmup_epochs"], total, lr)
            xb = prep(Xtr_ep[idx])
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
        pv = predict(model, X["val"], dev, prep=prep)
        vf1 = f1_score(y["val"], pv.argmax(1), average="macro")
        vacc = float((pv.argmax(1) == y["val"]).mean())
        vloss = weighted_nll(pv, y["val"], cw.numpy())
        log.append(dict(epoch=ep, train_loss=tl / n, val_macro_f1=vf1, val_acc=vacc, val_loss=vloss,
                        epoch_sec=time.perf_counter() - t0))
        if vf1 > best_f1:
            best_f1, best_ep, best_vloss, bad = vf1, ep, vloss, 0
            torch.save(model.state_dict(), d / "best.pt")
        else:
            bad += 1
            if bad >= tc["early_stopping_patience"]:
                break
    total_sec = time.perf_counter() - t_run
    pd.DataFrame(log).to_csv(d / "log.csv", index=False)

    summ = dict(protocol=protocol, method=method, rep=rep, fold=fold, lr=lr, t=t, train_seed=seed, best_epoch=best_ep,
                stop_epoch=len(log) - 1, n_epochs_run=len(log), best_val_macro_f1=best_f1, best_val_loss=best_vloss,
                total_train_sec=total_sec, mean_epoch_sec=float(np.mean([r["epoch_sec"] for r in log])),
                n_train=n, n_val=len(X["val"]), n_test=len(sp["test"]), commit=gi["commit"], dirty=gi["dirty"])
    if train_only:
        (d / "summary.json").write_text(json.dumps(summ, indent=1))
        (d / "TRAINED").write_text("ok\n")
        return summ

    # Test fold'u yalnız burada, bir kez: en iyi (iç val) checkpoint ile son tahmin.
    model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
    _write_oof(d, sp, y, n_classes, predict(model, X["test"], dev, prep=prep))
    (d / "summary.json").write_text(json.dumps(summ, indent=1))
    (d / "DONE").write_text("ok\n")
    return summ


def _write_oof(d: Path, sp: dict, y: dict, n_classes: int, pt: np.ndarray) -> None:
    pos = pt[:, -1]  # P2: Ictal olasılığı; P3: Ictal (sınıf 2) olasılığı
    oof = pd.DataFrame(dict(seg_id=sp["test"], y_true=y["test"], y_prob=pos, y_pred=pt.argmax(1)))
    for c in range(n_classes):
        oof[f"prob_{c}"] = pt[:, c]
    oof.to_csv(d / "oof_pred.csv", index=False)


def predict_test(cfg: dict, protocol: str, method: str, rep: int, fold: int, lr: float, t: int,
                 selection_sha256: str) -> Path:
    """Eğitilmiş (TRAINED) bir koşunun test tahmini. Yalnız lr seçim dosyası yazıldıktan sonra çağrılır;
    seçim dosyasının sha256'sı koşu kaydına (test_pred.json) yazılır. Zaten DONE ise dokunulmaz."""
    d = run_dir(cfg, protocol, method, rep, fold, lr, t)
    if is_done(d):
        return d
    assert (d / "TRAINED").exists(), f"not trained: {d}"
    sp = load_split(cfg, protocol, rep, fold)
    assert_no_leak(sp)
    y, n_classes = _labels(cfg, protocol, sp)
    seed_all(train_seed(cfg, rep, t))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_net(method, n_classes, cfg["train"]["dropout"], pretrained=False).to(dev)
    model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
    pt = predict(model, load_inputs(cfg, method, sp["test"]), dev, prep=prep_fn(method))
    _write_oof(d, sp, y, n_classes, pt)
    (d / "test_pred.json").write_text(json.dumps(dict(lr_selection_sha256=selection_sha256, git=git_info(cfg),
                                                      time=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1))
    (d / "DONE").write_text("ok\n")
    return d


def backfill_val_loss(cfg: dict, protocol: str, method: str, rep: int, fold: int, lr: float | None = None,
                      t: int = 0) -> dict:
    """Eski (Faz 4) koşularda val loss kaydı yok: best.pt ile YALNIZ iç val üzerinde hesaplanır, ayrı dosyaya
    (val_eval.json) yazılır; mevcut dosyaların üzerine yazılmaz. Test verisi yüklenmez."""
    d = run_dir(cfg, protocol, method, rep, fold, lr, t)
    f = d / "val_eval.json"
    if f.exists():
        return json.loads(f.read_text())
    sp = load_split(cfg, protocol, rep, fold)
    assert_no_leak(sp)
    y, n_classes = _labels(cfg, protocol, sp)
    seed_all(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_net(method, n_classes, cfg["train"]["dropout"], pretrained=False).to(dev)
    model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
    pv = predict(model, load_inputs(cfg, method, sp["val"]), dev, prep=prep_fn(method))
    out = dict(val_macro_f1=float(f1_score(y["val"], pv.argmax(1), average="macro")),
               val_loss=weighted_nll(pv, y["val"], class_weights(y["train"], n_classes).numpy()))
    f.write_text(json.dumps(out, indent=1))
    return out

"""Second backbone control (EfficientNet-B0): training grid (--worker i --n-workers n) and CNN latency (--latency).

Pre-registration: docs/reports/preregistration_effb0.md. Inputs: the unchanged image caches cache/{method}/clean.
Runs: runs/{P}/effb0_{method}/rep{r}_fold{k}[_t{t}]. Resumable (finished runs are skipped).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from eeg02 import backbone  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402

CFG = load_config()
ap = argparse.ArgumentParser()
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--n-workers", type=int, default=1)
ap.add_argument("--latency", action="store_true", help="CNN-only latency, ResNet18 vs EfficientNet-B0 (exploratory)")
a = ap.parse_args()

if a.latency:
    # Same protocol as D2 (scripts/05b_d2_train_infer.py): batch 1, 10 warm-up + 100 timed, median and IQR;
    # one CPU core, and GPU including host-device copies. Latency does not depend on weights or image content,
    # so untrained networks and fixed random uint8 images are used.
    import copy

    import pandas as pd
    import torch

    from eeg02 import bench
    from eeg02.train import build_model, to_input

    bench.set_single_core()
    torch.set_num_threads(1)
    g = np.random.default_rng(42)
    imgs = [torch.from_numpy(g.integers(0, 256, (1, 3, 224, 224), dtype=np.uint8)) for _ in range(110)]
    warm, meas = imgs[:10], imgs[10:]

    def timed(fn, sync):
        for x in warm:
            fn(x)
        if sync:
            torch.cuda.synchronize()
        ts = []
        for x in meas:
            t0 = time.perf_counter_ns()
            fn(x)
            if sync:
                torch.cuda.synchronize()
            ts.append((time.perf_counter_ns() - t0) / 1e6)
        q1, med, q3 = np.percentile(ts, [25, 50, 75])
        return med, q3 - q1

    rows = []
    nets = {"resnet18": build_model(3, CFG["train"]["dropout"], pretrained=False),
            "efficientnet_b0": backbone.build_efficientnet_b0(3, CFG["train"]["dropout"], pretrained=False)}
    for name, net in nets.items():
        net.eval()
        with torch.no_grad():
            c = timed(lambda x: net(to_input(x)), False)
            row = dict(network=name, params=sum(p.numel() for p in net.parameters()),
                       cnn_cpu1_ms_median=c[0], cnn_cpu1_ms_iqr=c[1])
            if torch.cuda.is_available():
                ng = copy.deepcopy(net).cuda()
                gq = timed(lambda x: ng(to_input(x.cuda())).cpu(), True)
                row.update(cnn_gpu_ms_median=gq[0], cnn_gpu_ms_iqr=gq[1])
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(docs_root(CFG) / "results" / "effb0_latency.csv", index=False)
    sys.exit()

from eeg02.train import is_done, run_dir, run_fold  # noqa: E402

jobs = [(P, backbone.PREFIX + m, r, k, t) for t in (0, 1, 2) for r in (0, 1, 2) for P in ("P3", "P2")
        for m in backbone.METHODS for k in range(5)]
assert len(jobs) == 450
mine = [j for j in jobs[a.worker::a.n_workers] if not is_done(run_dir(CFG, j[0], j[1], j[2], j[3], None, j[4]))]
t0 = time.time()
for i, (P, m, r, k, t) in enumerate(mine, 1):
    s = run_fold(CFG, P, m, r, k, t=t)
    el = time.time() - t0
    print(f"[{i}/{len(mine)}] {P} {m} r{r} f{k} t{t} valF1={s['best_val_macro_f1']:.3f} | {el/60:.1f}m, "
          f"ETA {el/i*(len(mine)-i)/60:.1f}m", flush=True)

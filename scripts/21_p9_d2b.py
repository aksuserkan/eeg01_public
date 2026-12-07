"""Phase 9 D2b cost for the 6 methods: transform (single-core CPU, 10 warm-up + 100 timed, median/IQR; same a priori
segments as Phases 3-4), network inference batch=1 (GPU incl. H2D/D2H; single-core CPU), end-to-end (preprocessed
signal -> transform -> network), parameter count, forward FLOPs (torch FlopCounterMode, 1 sample), training time
(mean over the lr_tuned runs). Run when no training is active. -> docs/results/d2b_cost.csv
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from eeg02 import bench  # noqa: E402
from eeg02.config import docs_root, load_config  # noqa: E402
from eeg02.data import load_signals  # noqa: E402
from eeg02.models_1d import signal_tensor  # noqa: E402
from eeg02.phase9 import METHODS  # noqa: E402
from eeg02.reps import transform  # noqa: E402
from eeg02.train import SIGNAL_METHODS, build_net, prep_fn, run_dir  # noqa: E402

bench.set_single_core()
torch.set_num_threads(1)
cfg = load_config()
RES = docs_root(cfg) / "results"
ids, X = load_signals(cfg, preprocessed=True)
meas = [X[i] for i in range(0, 500, 5)]
warm = [X[i] for i in range(2, 50, 5)]
assert len(meas) == 100 and len(warm) == 10
dev = torch.device("cuda")


def stats(ts):
    q1, med, q3 = np.percentile(np.asarray(ts) * 1e3, [25, 50, 75])
    return med, q3 - q1, q1, q3


def time_fn(fn, warm_in, meas_in, sync=False):
    for w in warm_in:
        fn(w)
    if sync:
        torch.cuda.synchronize()
    out = []
    for m in meas_in:
        t0 = time.perf_counter_ns(); fn(m)
        if sync:
            torch.cuda.synchronize()
        out.append((time.perf_counter_ns() - t0) / 1e9)
    return stats(out)


def to_tensor(m, x):
    if m in SIGNAL_METHODS:
        return signal_tensor(x[None])
    return torch.from_numpy(np.ascontiguousarray(transform(m, x).transpose(2, 0, 1)))[None]


d1b = pd.read_csv(RES / "d1b_metrics.csv")
rows = []
for m in METHODS:
    tr = bench.time_method(m, warm, meas)
    net = build_net(m, 3, cfg["train"]["dropout"], pretrained=False)
    net.load_state_dict(torch.load(run_dir(cfg, "P3", m, 0, 0) / "best.pt", map_location="cpu")); net.eval()
    prep = prep_fn(m)
    ins = [to_tensor(m, x) for x in meas + warm]
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            net(prep(ins[0]))
        flops = fc.get_total_flops()
        cpu = time_fn(lambda a: net(prep(a)), ins[100:], ins[:100])
        netg = copy.deepcopy(net).to(dev)
        gpu = time_fn(lambda a: netg(prep(a.to(dev))).cpu(), ins[100:], ins[:100], sync=True)
        e2e_cpu = time_fn(lambda x: net(prep(to_tensor(m, x))), warm, meas)
        e2e_gpu = time_fn(lambda x: netg(prep(to_tensor(m, x).to(dev))).cpu(), warm, meas, sync=True)
    sel = d1b[(d1b.arm == "lr_tuned") & (d1b.method == m)]
    tsec = {P: np.mean([json.loads((Path(d) / "summary.json").read_text())["total_train_sec"]
                        for d in sel[sel.protocol == P].run_dir]) for P in ("P3", "P2")}
    rows.append(dict(method=m, transform_ms_median=tr["total_ms_median"], transform_ms_iqr=tr["total_ms_iqr"],
                     params=sum(p.numel() for p in net.parameters()), gflops_forward=flops / 1e9,
                     cnn_cpu1_ms_median=cpu[0], cnn_cpu1_ms_iqr=cpu[1], cnn_gpu_ms_median=gpu[0], cnn_gpu_ms_iqr=gpu[1],
                     e2e_cpu1_ms_median=e2e_cpu[0], e2e_cpu1_ms_iqr=e2e_cpu[1], e2e_cpu1_ms_q1=e2e_cpu[2],
                     e2e_cpu1_ms_q3=e2e_cpu[3], e2e_gpu_ms_median=e2e_gpu[0], e2e_gpu_ms_iqr=e2e_gpu[1],
                     e2e_gpu_ms_q1=e2e_gpu[2], e2e_gpu_ms_q3=e2e_gpu[3],
                     train_sec_mean_P3_tuned=tsec["P3"], train_sec_mean_P2_tuned=tsec["P2"]))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(RES / "d2b_cost.csv", index=False)

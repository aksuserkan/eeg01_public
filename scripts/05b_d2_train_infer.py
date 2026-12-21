"""D2 (kalan): eğitim süresi, CNN inference (batch=1; GPU, tek çekirdek CPU) ve uçtan uca (dönüşüm+CNN) -> results/d2_train_infer.csv.

CNN gecikmesi ağırlıklardan bağımsızdır; P3 rep0_fold0 en iyi checkpoint'i kullanılır. Ölçüm segmentleri Faz 3 ile aynı (a priori):
ölçüm = her 5. segment (100), ısınma = indeks 2,7,...,47 (10). Ön işleme (bant geçiren) süreye dahil değil.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from eeg01 import bench  # noqa: E402
from eeg01.config import data_root, docs_root, load_config  # noqa: E402
from eeg01.data import load_signals  # noqa: E402
from eeg01.reps import transform  # noqa: E402
from eeg01.train import build_model, run_dir, to_input  # noqa: E402

bench.set_single_core()
torch.set_num_threads(1)
cfg = load_config(); root = data_root(cfg)
docs = docs_root(cfg)
ids, X = load_signals(cfg, preprocessed=True)
meas = [X[i] for i in range(0, 500, 5)]
warm = [X[i] for i in range(2, 50, 5)]
assert len(meas) == 100 and len(warm) == 10
methods = ["connectogram", "nvg", "hvg", "rp"]


def stats(ts):
    a = np.asarray(ts) * 1e3
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return med, q3 - q1


def time_fn(fn, warm_in, meas_in, sync=False):
    for w in warm_in:
        fn(w)
    if sync: torch.cuda.synchronize()
    out = []
    for m in meas_in:
        t0 = time.perf_counter_ns()
        fn(m)
        if sync: torch.cuda.synchronize()
        out.append((time.perf_counter_ns() - t0) / 1e9)
    return stats(out)


rows = []
# --- eğitim süresi (15 koşu ort.) ---
tr = {}
for P in ("P3", "P2"):
    for m in methods:
        S = [json.loads((run_dir(cfg, P, m, r, k) / "summary.json").read_text()) for r in range(3) for k in range(5)]
        tr[(P, m)] = dict(train_runs=len(S), mean_epoch_sec=np.mean([s["mean_epoch_sec"] for s in S]),
                          mean_stop_epoch=np.mean([s["n_epochs_run"] for s in S]), mean_best_epoch=np.mean([s["best_epoch"] for s in S]),
                          mean_total_train_sec=np.mean([s["total_train_sec"] for s in S]),
                          std_total_train_sec=np.std([s["total_train_sec"] for s in S], ddof=1))
# --- inference ---
dev = torch.device("cuda")
for m in methods:
    ck = run_dir(cfg, "P3", m, 0, 0) / "best.pt"
    net = build_model(3, cfg["train"]["dropout"], pretrained=False)
    net.load_state_dict(torch.load(ck, map_location="cpu")); net.eval()
    imgs = [torch.from_numpy(np.ascontiguousarray(transform(m, x).transpose(2, 0, 1)))[None] for x in meas + warm]
    im_m, im_w = imgs[:100], imgs[100:]
    with torch.no_grad():
        netc = net
        cpu_fn = lambda im: netc(to_input(im))
        cpu_med, cpu_iqr = time_fn(cpu_fn, im_w, im_m)
        import copy
        netg = copy.deepcopy(net).to(dev)
        gpu_fn = lambda im: netg(to_input(im.to(dev))).cpu()  # H2D + ileri + D2H dahil (batch=1)
        gpu_med, gpu_iqr = time_fn(gpu_fn, im_w, im_m, sync=True)
        # uçtan uca: ham (ön işlenmiş) sinyal -> dönüşüm (CPU, tek çekirdek) -> CNN
        tens = lambda x: torch.from_numpy(np.ascontiguousarray(transform(m, x).transpose(2, 0, 1)))[None]
        e2e_cpu = time_fn(lambda x: netc(to_input(tens(x))), warm, meas)
        e2e_gpu = time_fn(lambda x: netg(to_input(tens(x).to(dev))).cpu(), warm, meas, sync=True)
    rows.append(dict(method=m, cnn_gpu_ms_median=gpu_med, cnn_gpu_ms_iqr=gpu_iqr, cnn_cpu1_ms_median=cpu_med, cnn_cpu1_ms_iqr=cpu_iqr,
                     e2e_gpu_ms_median=e2e_gpu[0], e2e_gpu_ms_iqr=e2e_gpu[1], e2e_cpu1_ms_median=e2e_cpu[0], e2e_cpu1_ms_iqr=e2e_cpu[1]))
    print(rows[-1], flush=True)
inf = pd.DataFrame(rows).set_index("method")
out = []
for P in ("P3", "P2"):
    for m in methods:
        out.append(dict(protocol=P, method=m, **tr[(P, m)], **inf.loc[m].to_dict()))
pd.DataFrame(out).to_csv(docs / "results" / "d2_train_infer.csv", index=False)
print(pd.DataFrame(out).round(3).to_string())

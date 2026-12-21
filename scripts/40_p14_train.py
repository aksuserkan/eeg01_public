"""Phase 14 B: training with online noise on the TRAINING fold only (pre-registration §B).

6 methods x {P3, P2} x 15 split-folds, t = 0, lr = 1e-4 -> runs/{P}/{method}_noiseaug/rep{r}_fold{k}. Every epoch each
training segment is perturbed with p = 0.5 (band-limited Gaussian, edges log-uniform 0.5-80 Hz, SNR U(5,35) dB;
seed = sha256(seg_id|epoch|fold)), then preprocessed and transformed on the fly (spawned CPU pool). Validation and test
come clean from the cache. Asserts: perturbed ids ⊆ train, ∩ (val ∪ test) = ∅, training seeds ∩ test-generator seeds
= ∅. Per run: aug_log.json. Resumable (DONE). Parallel: --worker i --n-workers n; progress + ETA in logs.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from eeg01 import phase14 as p14  # noqa: E402
from eeg01.config import data_root, load_config  # noqa: E402
from eeg01.data import load_signals  # noqa: E402

METHODS = ["rp", "connectogram", "nvg", "hvg", "stft", "resnet1d"]   # RP first: slowest per epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="+", default=["P3", "P2"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=None, help="smoke test only")
    ap.add_argument("--out-root", default=None, help="smoke test only")
    a = ap.parse_args()
    pool = mp.get_context("spawn").Pool(a.procs)       # before any CUDA initialisation
    import torch
    from eeg01.splits import load_split
    from eeg01.train import AUG_SUFFIX, is_done, run_dir, run_fold

    cfg = load_config()
    LR = cfg["train"]["lr"]
    ids, R = load_signals(cfg, preprocessed=False)
    raw = dict(zip(ids, R))
    test_seeds = p14.test_seed_set(ids)
    jobs = [(P, m, r, k) for r in cfg["splits"]["repeats"] for k in range(cfg["splits"]["n_folds"])
            for m in a.methods for P in a.protocols]
    out = (lambda j: Path(a.out_root) / j[0] / (j[1] + AUG_SUFFIX) / f"rep{j[2]}_fold{j[3]}") if a.out_root else \
          (lambda j: run_dir(cfg, j[0], j[1] + AUG_SUFFIX, j[2], j[3], LR, 0))
    pending = [j for j in jobs if not is_done(out(j))]
    mine = pending[a.worker::a.n_workers]
    prog = data_root(cfg) / "logs" / f"phase14_train_w{a.worker}.json"
    prog.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} done, {len(pending)} pending; worker {a.worker}: {len(mine)}",
          flush=True)
    t0 = time.time()
    for i, (P, m, r, k) in enumerate(mine):
        sp = load_split(cfg, P, r, k)
        fold_tag = f"rep{r}_fold{k}"
        hold = set(sp["val"]) | set(sp["test"])
        log = []

        def epoch_aug(ep, train_ids):
            sel = [(pos, sid) for pos, sid in enumerate(train_ids) if p14.train_noise_draw(sid, ep, fold_tag)]
            seeds = {p14.train_seed(sid, ep, fold_tag) for _, sid in sel}
            assert not {sid for _, sid in sel} & hold, "noise reached val/test"
            assert {sid for _, sid in sel} <= set(sp["train"])
            assert not seeds & test_seeds, "training seed collides with a test-generator seed"
            res = pool.map(p14._aug_job, [(m, sid, raw[sid], ep, fold_tag, cfg) for _, sid in sel])
            assert [s for s, _ in res] == [sid for _, sid in sel] and all(x is not None for _, x in res)
            arr = np.stack([x for _, x in res])
            if m == "resnet1d":
                xt = torch.from_numpy(arr)[:, None, :]
            else:
                assert arr.shape[1:] == (224, 224, 3) and arr.dtype == np.uint8
                xt = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
            log.append(dict(epoch=ep, n_noisy=len(sel), n_train=len(train_ids)))
            return [pos for pos, _ in sel], xt

        d = out((P, m, r, k))
        s = run_fold(cfg, P, m + AUG_SUFFIX, r, k, lr=LR, t=0, max_epochs=a.max_epochs, epoch_aug=epoch_aug,
                     out_dir=d if a.out_root else None)
        (d / "aug_log.json").write_text(json.dumps(dict(
            generator="band-limited Gaussian, edges logU(0.5,80) Hz, SNR U(5,35) dB, p=0.5, online",
            seed="sha256(seg_id|epoch|fold)[:8]", fold_tag=fold_tag, epochs=log,
            noisy_share=float(np.mean([e["n_noisy"] / e["n_train"] for e in log])),
            asserts="perturbed ⊆ train; ∩ (val ∪ test) = ∅; seeds ∩ test seeds = ∅ (every epoch)"), indent=1))
        if s["best_val_macro_f1"] < 0.33 and s["n_epochs_run"] >= 11:
            print(f"WARNING: val F1 < 0.33 for {(P, m, r, k)}", flush=True)
        el = time.time() - t0
        eta = el / (i + 1) * (len(mine) - i - 1)
        prog.write_text(json.dumps(dict(worker=a.worker, done=i + 1, total=len(mine), elapsed_s=el, eta_s=eta,
                                        last=[P, m, r, k], updated=time.strftime("%H:%M:%S"))))
        print(f"[{i+1}/{len(mine)}] {P} {m:12s} rep{r} f{k} ep={s['n_epochs_run']:2d} valF1={s['best_val_macro_f1']:.3f} "
              f"{s['total_train_sec']:4.0f}s | {el/60:5.1f}m, ETA {eta/60:5.1f}m", flush=True)
    pool.close()


if __name__ == "__main__":
    main()

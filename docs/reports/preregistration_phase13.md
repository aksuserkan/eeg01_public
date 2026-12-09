# Pre-registration — Phase 13: validation-only sensitivity and ablation of representation parameters

Written and committed **before any Phase 13 search run is trained** (2026-12-09). The commit hash of this file is
recorded in the Phase 13 report and in `ablation_selected.json`. Anything decided after search results are seen is
labelled *exploratory*.

## 1. Principle
- The frozen (a priori) results of Phase 9 stay the main results. Tuned versions are reported separately under the
  label **`tuned`**.
- Selection uses **internal validation only** (the 15 % stratified split of each outer training fold). Outer test
  folds are not loaded during the search: search runs are trained with `train_only=True` (no test tensor is built),
  and search records (`ablation_trials.csv`) contain no test field. A script assertion enforces this.
- **Every method gets the same budget: K = 7 candidates** (≤ 9 as planned), the frozen default included. Candidates
  are evaluated at the same frozen training protocol (§4 of `todo.md`; lr = 1e-4, Phase 4/9 `fixed` arm). Learning
  rate is **not** tuned in this phase (lr tuning is Phase 9's `lr_tuned` arm; crossing both would exceed the budget).

## 2. Fixed elements
Data, frozen grouped splits (`splits/{P3,P2}/rep{r}_fold{k}.json`, r ∈ {0,1,2}, 5 folds, 15 % internal val),
ResNet18 (ImageNet) / 1D-ResNet (scratch), AdamW lr 1e-4 wd 1e-4, cosine + 1-epoch warm-up, batch 32, ≤ 60 epochs,
early stopping patience 10 on val macro-F1, weighted CE (training-fold weights), dropout 0.25, no augmentation, AMP,
deterministic mode. Training seed 42 + r + 100·t. Existing result files are not overwritten.

## 3. Search spaces (7 candidates per method; c0 = frozen default, c6 = common "no filter" candidate)
Structure for every method: one 3-level "resolution / structure" factor × one 2-level "coding / scaling" factor
(c0–c5), plus c6 = the **common factor**: 0.5–85 Hz band-pass **off** (raw cropped signal, every other parameter
frozen) — the same change in all methods. RP has three spec'd factors (τ, RR, binary/continuous); its 6 slots are
one-factor-at-a-time around the default so that every planned level appears.

| Method | c0 (frozen) | c1 | c2 | c3 | c4 | c5 | c6 |
|---|---|---|---|---|---|---|---|
| Connectogram | multi-scale jump [1,3,5], win 128 / hop 64 | multi, 64/32 | multi, 256/128 | single scale jump=1, 128/64 | single, 64/32 | single, 256/128 | no filter |
| NVG | whole segment, ÷max | whole, raw density | whole, log | windowed 128/64, ÷max | windowed, raw | windowed, log | no filter |
| HVG | as NVG | | | | | | |
| RP | τ=1, RR 10 %, binary | τ=2 | τ=4 | RR 5 % | RR 20 % | continuous (τ=1, no threshold) | no filter |
| STFT | Hann 256, dB | 128, dB | 512, dB | 256, linear | 128, linear | 512, linear | no filter |
| 1D-ResNet | stem kernel 7, z-score | k 15, z | k 31, z | k 7, max-abs | k 15, max-abs | k 31, max-abs | no filter |

Definitions:
- **Connectogram**: hop = win/2 (the 50 % overlap of the frozen setting); single scale = one jump-1 layer copied to
  3 channels; all other parameters (bit-depth 4, windowSize 2, threshold −1, gGram v2 semantics) frozen.
- **NVG/HVG scaling** (applied to the area-pooled edge density d of each output pixel): ÷max = d / max(d) (frozen);
  raw = d itself (absolute density in [0,1]); log = log(1 + c) / log(1 + max c) with c = d·A the edge count per pixel
  (A = input cells per output pixel). **Windowed** (motivated by an earlier internal design): 128-sample windows,
  hop 64 (63 windows); one VG per window (`ts2vg`, undirected, unweighted); each 128×128 adjacency mean-pooled to
  16×16 blocks (A = 64); blocks placed row-major in time order on an 8×8 grid (128×128, one empty cell); area
  resize to 224×224; channel copy.
- **RP**: m = 3; RR = per-sample quantile of off-diagonal distances (as frozen). Continuous = 1 − D/max(D)
  (Euclidean, τ = 1), area-pooled, ÷max.
- **STFT**: hop 32, periodic Hann, 0–85 Hz bins, low frequency at the bottom (as frozen). linear = per-sample min-max
  of |STFT| instead of dB.
- **1D-ResNet**: stem Conv1d kernel k, padding k//2 (everything else frozen); max-abs = x / max|x| per sample.
- All representation parameters are fold-independent (no training statistic), so each candidate has **one** clean
  cache `cache/p13_{method}_{cid}/clean/`; runs `runs/{P}/p13_{method}_{cid}/rep{r}_fold{k}[_t{t}]`. c0 reuses the
  Phase 9 `fixed`-arm runs and caches unchanged.

## 4. Search and selection
- Search: every candidate × {P3, P2} × 15 split-folds, training seed t = 0 (c0: existing). New runs:
  6 methods × 6 candidates × 2 × 15 = **1080**.
- **Selection rule** per (protocol, method, rep, fold): max internal-val macro-F1 (best epoch); ties → min weighted
  val CE at the best epoch; remaining ties → lowest candidate index (c0 first). Inputs: `summary.json` (and, for
  Phase 4 c0 runs, `val_eval.json`) only.
- `docs/results/ablation_selected.json` is written after the last search run and **before** any final run or test
  prediction; it carries a UTC timestamp, this file's commit hash, and its sha256 is printed and stored in every
  subsequent test prediction record (`test_pred.json`).
- **Selection stability**: per (protocol, method), share of the 15 split-folds that selected the modal candidate,
  and the full selection histogram.

## 5. Final (`tuned`) arm and endpoints
- For each (protocol, method, rep, fold) the selected candidate is retrained with t = 1, 2 (t = 0 is the search run;
  if c0 is selected, the Phase 9 runs are reused). Test predictions are made only after §4's file exists.
- `tuned` arm metric per split-fold = mean over t ∈ {0,1,2}; mean ± SD over the 15 split-folds. Reference = Phase 9
  `fixed` arm (same lr, same seeds, frozen parameters).
- Tests (secondary, Nadeau–Bengio corrected t on the 15 seed-averaged split-fold values):
  (a) `tuned` vs frozen per method, Holm over the 6 methods, per protocol; (b) the Phase 9 decision comparison
  (best representation vs best baseline by mean) repeated within the `tuned` arm, plus all 15 pairs with Holm.
  Results are labelled `tuned`; they do not replace the pre-registered Phase 9 decision.
- **Descriptive ablation on test** (after the selection file exists, not used for any decision): t = 0 test
  macro-F1 of every candidate, reported beside its val macro-F1 in `ablation_tables.csv`.
- **Retraining noise floor**: from Phase 9 runs at lr = 1e-4 (t ∈ {0,1,2}), σ_seed = pooled within-cell SD of
  best val macro-F1 across seeds (cells = method × split-fold), per protocol. A difference between two 15-fold mean
  val macro-F1 values is called **indistinguishable** if |Δ| < δ = 1.96·σ_seed·√(2/15); a single-fold val difference
  is indistinguishable if |Δ| < 1.96·σ_seed·√2. Both are reported with the ablation tables.
- **Cost**: transform time (single-core CPU, 10 warm-up + 100 timed, median/IQR, same 110 segments as D2), raw
  representation size and PNG size, for every candidate; selected candidates flagged (`d2_tuned.csv`).

## 6. Limitations stated in advance
- P2 internal validation has 35 segments; val macro-F1 saturates (often 1.0), so ties are frequent and selection may
  be unstable. This is reported, not corrected.
- One training seed is used in the search; per-fold selection on 57 (P3) / 35 (P2) val segments is noisy relative
  to σ_seed.

## 7. Disk handling and stopping rules
- After the selection file is written and all test predictions are made, checkpoints (`best.pt`) of **non-selected**
  search runs are deleted to stay inside disk limits (logs, summaries and predictions are kept).
- Collapse, NaN, or val macro-F1 < 0.33 → stop and report. If the time estimate exceeds 6 h, ask before continuing.

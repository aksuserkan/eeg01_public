# Pre-registration — second backbone (EfficientNet-B0) on Bonn (revision, Phase 16)

Written and committed before any model of this control is trained (2026-12-14). Approved by the user on 2026-12-14.
Code: `src/eeg02/backbone.py`, `scripts/57_effb0_run.py`, `scripts/58_effb0_analysis.py`, `tests/test_backbone.py`.

## 1. What was already known
All Bonn and CHB-MIT results with ResNet18. These include the Phase 13 equal-budget ablation, the 40 Hz low-pass
control (`preregistration_lp40.md`, GAP_SHRINKS) and the graph-feature control (`preregistration_graph_features.md`,
UNRESOLVED for NVG and HVG). With ResNet18 (`fixed` arm, macro-F1, mean of 15 split-folds), the P3 gap
STFT − Connectogram is 0.028. On P3 the order of the five image inputs is STFT > Connectogram > RP > HVG > NVG. No
EfficientNet-B0 model has been trained on these data.

This is therefore a **post hoc, exploratory** control with rules fixed in advance. Its aim is robustness, not a higher
score: does the comparison depend on the choice of ResNet18? It cannot change the outcome of the primary comparison
(`preregistration_phase9.md`), and its result does not replace any ResNet18 result.

## 2. Question
Do the gap between the STFT baseline and Connectogram, and the order of the image representations, stay the same when
the 2D network is EfficientNet-B0 in place of ResNet18?

## 3. Design
- **The only change:** the 2D network. torchvision `efficientnet_b0` with ImageNet weights `IMAGENET1K_V1`, full
  fine-tune. The classifier head is replaced exactly as for ResNet18: Dropout(0.25) + Linear(1280, n_classes). The
  other parts of the architecture keep their torchvision defaults (including stochastic depth 0.2).
- **Inputs:** the unchanged image caches of Connectogram, NVG, HVG, RP and STFT (0.5–85 Hz, `cache/{method}/clean`),
  224 × 224, ImageNet mean/std. No representation parameter changes.
- **The 1D-ResNet baseline** has no image input. It is not retrained; its `fixed`-arm runs are used as they are.
- **Training:** every setting of the `fixed` arm. Learning rate 1e-4, AdamW, weight decay 1e-4, cosine with 1 warm-up
  epoch, batch 32, at most 60 epochs, early stopping with patience 10 on inner-validation macro-F1, weighted CE, no
  augmentation, AMP and deterministic mode.
- **Grid:** 5 inputs × {P3, P2} × 15 frozen split-folds × 3 training seeds (42 + r + 100 t) = 450 runs.
- **Selection:** early stopping on inner validation only. Nothing is tuned, and the test folds are used for no decision.
- **Known limitation, stated in advance:** EfficientNet is usually trained with a larger learning rate than 1e-4.
  The learning rate is kept on purpose, so that the network is the only change. A lower score of EfficientNet-B0 is
  therefore not evidence that the network is worse.

## 4. Analysis (macro-F1, seed-averaged per split-fold)
- **Primary (P3):** gap = STFT − Connectogram with ResNet18 (`fixed` arm) and with EfficientNet-B0, and the paired
  change of the gap (Nadeau–Bengio corrected t-test and 95 % CI).
  - **GAP_PERSISTS:** gap(B0) ≥ 0.5 × gap(R18).
  - **GAP_SHRINKS:** 0 < gap(B0) < 0.5 × gap(R18).
  - **GAP_REVERSES:** gap(B0) ≤ 0.
  The category is descriptive; its uncertainty is given by the CI of the change.
- **Secondary:**
  - S1: change of each image input (B0 − R18), Holm over 5 per protocol.
  - S2: Kendall τ_b between the mean scores of the five image inputs under the two networks, per protocol. The 95 %
    interval comes from a percentile bootstrap over the 15 split-folds (2000 resamples, seed 42; the same indices for
    both networks). With 5 items τ_b takes few values; it is reported as description, not as a test.
  - S3: all 15 pairs of the six methods (images and STFT with B0, 1D-ResNet unchanged), Holm per protocol.
  - S4: whether any image under B0 has a higher mean than both baselines (STFT with B0, 1D-ResNet).
  - S5: the same for P2; STFT − best image under B0 (the best image is chosen from the test means, so this is
    descriptive only).
- **Exploratory, no criterion:** CNN-only inference latency of ResNet18 and EfficientNet-B0. The protocol is that of
  D2 (batch 1, 10 warm-up + 100 timed runs, median and IQR, one CPU core, and GPU with host-device copies;
  `scripts/57_effb0_run.py --latency`). The registered cost criterion of RQ3 is not re-evaluated with it.
- A non-significant difference is not described as equivalence. All results are reported whatever they are, in the
  supplementary material (Table S8), and the manuscript names this control as post hoc.

## 5. Check before training
`scripts/58_effb0_analysis.py --dry-run` reads the ResNet18 runs in place of the EfficientNet-B0 runs. Run on
2026-12-14, it gave a change of 0 for every method, τ_b = 1, and the P3 gap 0.028 of §1.

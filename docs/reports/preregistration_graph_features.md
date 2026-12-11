# Pre-registration — graph features of the visibility graphs on Bonn (revision, Phase 16)

Written and committed before any graph feature of this analysis is computed (2026-12-11). Approved by the user on
2026-12-11.

## 1. What was already known
All Bonn and CHB-MIT results, including the NVG and HVG image results, and that 97-98 % of the pixels of those images
are zero. The analysis is therefore **post hoc, exploratory**, with features, classifier and rule fixed in advance. It
cannot change the outcome of the primary comparison (`preregistration_phase9.md`).

## 2. Question
Is the weaker accuracy of NVG and HVG explained by turning the graph into a 224 x 224 image, or is it also present when
the same graph is described by network features?

## 3. Features (per segment, same undirected, unweighted graph of the 0.5-85 Hz filtered segment as for the images)
24 features per graph, all amplitude-invariant, chosen from common network statistics without looking at any result:
- degree: mean, standard deviation, skewness, kurtosis, maximum (log), entropy of the degree distribution;
- degree distribution: share of nodes with degree <=2, 3, 4, 5, 6, 7-8, 9-12, 13-20, 21-40, >40;
- structure: degree assortativity, mean local clustering coefficient, transitivity;
- link length |i - j|: mean and standard deviation of its natural logarithm, share of links longer than 8, 32, 128.

## 4. Classifier
- **Primary:** logistic regression (L2, C = 1, balanced class weights) on standardized features.
- Secondary: random forest (500 trees, balanced class weights, seed 42 + r).
- Nothing is tuned. Fitted on the inner training part of each frozen split-fold only (the validation part, which the
  networks use for early stopping, is left out). P3 and P2, 15 split-folds.

## 5. Analysis (macro-F1 per split-fold; Nadeau-Bengio corrected t-test)
- **Primary (P3, logistic regression):** features minus image (`lr_tuned` arm, seed-averaged) for NVG and for HVG, Holm
  over the two. For each graph:
  - **FEATURES_BETTER:** p < 0.05 and difference > 0 (the image step costs accuracy);
  - **FEATURES_WORSE:** p < 0.05 and difference < 0;
  - **UNRESOLVED:** otherwise.
- Secondary: P2; the random forest; NVG and HVG features together; the differences to the STFT and 1D-ResNet baselines.
- Features and image also differ in the classifier, so a difference is not attributed to pooling alone. A
  non-significant difference is not described as equivalence. All results are reported whatever they are.

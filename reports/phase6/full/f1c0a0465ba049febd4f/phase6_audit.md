# GridGuard AI Phase 6 audit

Full run `f1c0a0465ba049febd4f` ? 6 December 2026

## Decision

Phase 6 operated as configured. The saved objective was **unconstrained F2**. The 30% minimum was a separate threshold candidate. The frozen LightGBM bundle uses 0.25 SMOTENC, sigmoid calibration and threshold **0.11745158337609676**. Preserve that bundle as the Phase 6 result. Its outer precision was **23.61%**, so the current operating rule has insufficient evidence for a 30% precision requirement.

## Threshold selection and fallback

I checked all six saved selection curves against their threshold tables. The constrained rule first requires at least one alert and empirical precision ?30%, then maximizes recall among eligible thresholds. Ties are resolved by the first row in descending threshold order. A feasible row existed in every round. The code omits the constrained candidate if none qualifies and raises an error if that unavailable objective was requested. The default 0.50 is a separate candidate. There was no fallback in this run. The time of selection matters: each threshold used its own reserved subset of the outer training partition, after the calibration method had already been chosen.

| Round | F2 threshold | Selection precision at F2 | Outer precision at F2 | Constrained threshold | Selection precision at constrained threshold | Outer precision at constrained threshold |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.086806 | 22.36% | 22.19% | 0.152219 | 30.57% | 32.26% |
| 2 | 0.149171 | 27.20% | 28.64% | 0.176471 | 36.50% | 36.25% |
| 3 | 0.075872 | 20.55% | 20.96% | 0.131172 | 30.00% | 30.20% |
| 4 | 0.117199 | 27.37% | 27.02% | 0.140475 | 30.99% | 29.95% |
| 5 | 0.089385 | 23.13% | 22.03% | 0.191489 | 30.30% | 30.91% |
| Final | 0.117452 | 28.24% | ? | 0.134773 | 30.33% | ? |

The final constrained candidate had 64.01% recall on its 3,390-row threshold-selection subset. The outer folds estimate the performance of a selection procedure. The final bundle has its own fitted components and has yet to be scored on the reserved test population. Hitting 30% on a selection subset does not guarantee 30% on new data.

## Threshold strategies on the 33,897 training consumers

The following outer scores use each fold's threshold selected on its separate training-side subset. F2 was the original nested estimate. F1 and constrained recall are **retrospective replays of precomputed training-side rules**. Their per-rule outer data stayed independent of threshold fitting. Choosing a rule now based on these comparisons would require fresh evaluation of that choice.

| Fold-specific rule | Alerts | TP | FP | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Calibrated 0.50 | 787 | 522 | 265 | 66.33% | 18.05% | 0.2838 | 0.2113 |
| Max F1 | 3,154 | 1,289 | 1,865 | 40.87% | 44.57% | 0.4264 | 0.4378 |
| Max F2, original run | 8,372 | 1,977 | 6,395 | 23.61% | 68.36% | 0.3510 | 0.4957 |
| Max recall at ?30% selection precision | 5,161 | 1,633 | 3,528 | 31.64% | 56.47% | 0.4056 | 0.4881 |

The constrained replay removed 3,211 alerts and 2,867 false positives relative to F2, and detected 344 fewer labelled positives. One fold missed the 30% floor by about 0.05 percentage points.

The next table is **exploratory pooled OOF analysis**. The first three cutoffs were chosen and scored on the same pooled labels. Their apparent performance includes selection optimism. The illustrative inspection quotas use only rankings to select the alerts and are pooled capacity scenarios chosen for this audit. Scores come from different fold models and calibrators. Quotas use floor of the stated percentage of 33,897 and break score ties by ascending saved row index. At a quota boundary, applying the displayed score cutoff alone could exceed the cap.

| Pooled rule | Cutoff or boundary score | Alerts | TP | FP | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Max F1 | 0.219202 | 3,240 | 1,316 | 1,924 | 40.62% | 45.50% | 0.4292 | 0.4444 |
| Max F2 | 0.103912 | 7,057 | 1,866 | 5,191 | 26.44% | 64.52% | 0.3751 | 0.5009 |
| Max recall at ?30% | 0.140176 | 5,643 | 1,705 | 3,938 | 30.21% | 58.96% | 0.3995 | 0.4953 |
| Top 2.5% | 0.473739 | 847 | 552 | 295 | 65.17% | 19.09% | 0.2953 | 0.2223 |
| Top 5% | 0.320388 | 1,694 | 934 | 760 | 55.14% | 32.30% | 0.4073 | 0.3521 |
| Top 10% | 0.208324 | 3,389 | 1,340 | 2,049 | 39.54% | 46.33% | 0.4267 | 0.4480 |

## Ranking, calibration and inspection burden

| Metric | Historical Phase 5 LightGBM | Phase 6 selected calibration and F2 |
|---|---:|---:|
| Pooled Average Precision | 0.4473 | 0.4093 |
| ROC AUC | 0.8298 | 0.8170 |
| Brier score, lower is better | 0.0606 | 0.0628 |
| Log loss, lower is better | 0.2208 | 0.2296 |
| 10-bin ECE, lower is better | 0.0098 | 0.0045 |
| Recall | 21.54% | 68.36% |
| Precision | 71.12% | 23.61% |
| F2 | 0.2503 | 0.4957 |
| Alerts | 876 (2.58%) | 8,372 (24.70%) |
| TP / FP / FN / TN | 623 / 253 / 2,269 / 30,752 | 1,977 / 6,395 / 915 / 24,610 |

Phase 6 gained 46.82 percentage points of recall and generated 9.56 times as many alerts. It trailed the historical baseline on AP, ROC AUC, Brier score and log loss, while improving the reported binned ECE. Relative to Phase 6's own uncalibrated scores, the selected fold calibrators improved Brier score (0.0643 to 0.0628), log loss (0.2323 to 0.2296), and ECE (0.0211 to 0.0045). On the separate final calibration-selection subset, sigmoid had the lowest Brier score (0.06159), ahead of isotonic (0.06184) and uncalibrated (0.06276). The F2 threshold leaves probability metrics identical to the calibrated 0.50 rule.

At equal illustrative pooled budgets of 876, 3,154, 5,161 and 8,372 inspections, Phase 5 found 623, 1,368, 1,709 and 2,039 labelled positives. Phase 6 found 568, 1,291, 1,673 and 1,988. These exploratory comparisons strengthen the case for retaining the historical baseline as a ranking comparator. Phase 5 used a different training and selection recipe, so this comparison does not isolate the effect of SMOTE or any single pipeline change.

## Search and SMOTE implementation

The empty hyperparameter dictionary records **zero randomized overrides**. The winning final inner-search candidate used the Phase 6 LightGBM template with SMOTENC 0.25 and obtained mean AP **0.40372**. Default-template LightGBM with no treatment scored **0.39110**. The best randomized trial across all three models scored **0.38339**, while the best randomized LightGBM trial scored **0.38220**. The model-template configuration won within the four-draw-per-model search. The untreated baseline did not win. The fitted classifier records 150 trees, learning rate 0.1, 31 leaves, max depth ?1, minimum 20 samples per child and seed 42 in `model_parameters`.

The unchanged sampler source fits StandardScaler on continuous prepared training features before calculating SMOTENC neighborhoods. Binary columns and missing indicators are passed as categorical columns and checked for binary values after sampling. The continuous features are inverse-transformed before classifier fitting. Tomek and ENN branches clean in the scaled representation. The selected run used plain SMOTENC. Its final development counts changed from 21,703 majority and 2,024 minority to 21,703 majority and 5,425 minority. The ratio is minority divided by majority. Scaling prevents raw feature units from dominating distance directly, but extreme values and synthetic combinations of correlated features remain limitations. The sampler and its scaling are training-only steps.

## Split integrity and inference verification

- Checked the recorded file hashes against seven training/configuration inputs and five source files. Reconstructed all five original outer folds from training labels. Checked each round's development, calibration-fit, calibration-selection, threshold-selection and evaluation positions for disjoint coverage. Checked both cached inner splits per round against their reconstructed development indices and checked outer OOF identities and labels.
- Traced train-only fitting of the raw-consumption hybrid imputer, then feature-level imputation, missing indicators and the variance filter. The notebook slices row-local Phase 3 missingness indicators by index. The resampler receives only prepared training rows. Each calibrator fits predictions on its separate natural-prevalence subset, and the Brier-based calibration choice uses a different subset. Threshold selection uses a third subset, with outer predictions scored after choices are fixed. No outer-validation leakage was found in these checks. Historical full-window interpolation supports retrospective inference.
- Independently loaded the inference bundle and regenerated the entire 3,390-row final threshold-selection curve exactly from cached engineered features. Replayed 12 raw training-side probes through the full fitted imputer, feature pipeline, classifier and sigmoid calibrator. The maximum absolute probability difference was **0.0**, and all decisions matched at the saved threshold. The original fold classifiers were not persisted individually, so the fold audit uses source, split caches and saved OOF predictions.
- The audited run declares held-out usage false. Run input lineage, code paths and all evaluation row IDs were training-only. All **8,475 held-out test consumers remain reserved**. This audit opened no held-out test files, ran no training and changed no existing run artifacts.

## Phase 7 recommendation

Use the frozen bundle and the frozen F2 decision rule as the reference Phase 6 evaluation. Before opening the holdout, agree on expected inspection capacity and whether 30% is a target or a hard acceptance criterion. If capacity or precision is binding, pre-register a separate policy using training-side evidence, such as the final constrained candidate at **0.13477271725117224** or a fixed top-K quota with a deterministic tie-break. Expect uncertainty around the precision floor. Treat AP, calibration and review load as decision inputs, and keep Phase 5 as a comparator where a documented frozen training-only procedure is available. Avoid selecting or tuning any rule on the held-out labels. Use flagged accounts as screening candidates for human review.

## Evidence

[Run summary](summary.json) ? [Threshold comparison](threshold_comparison.csv) ? [Final threshold curve](threshold_curve.csv) ? [Calibration comparison](calibration_comparison.csv) ? [Candidate summary](candidate_summary.csv) ? [OOF predictions](oof_predictions.csv) ? [Pooled metrics](pooled_metrics.csv) ? [Reported baseline comparison](phase5_vs_phase6.csv) ? [Round configurations](selected_round_configurations.csv)

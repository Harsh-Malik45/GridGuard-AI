# GridGuard AI — Explainable AI Report

## 1. Executive Summary

Phase 8 investigates the behavior of the frozen
LightGBM electricity theft risk-screening model
using SHAP TreeExplainer.

The analysis includes global feature importance,
individual prediction explanations and
classification error group comparisons.

## 2. Model Configuration

- Model: LightGBM
- Calibration: sigmoid
- Frozen threshold: 0.11745158
- Explainability method: SHAP TreeExplainer
- Explanation space: Raw model output (log-odds)
- Model retraining: Not performed
- Threshold modification: Not performed

## 3. Analysis Dataset

| Parameter | Value |
|---|---:|
| Held-out consumers | 8,475 |
| Engineered features | 123 |
| Processed features | 140 |
| SHAP contributions | 1,186,500 |

## 4. Numerical Verification

- Phase 7 prediction consistency: True
- Maximum additivity error: 0.000000000000
- Invalid SHAP values: 0

## 5. Global Feature Importance

| Rank | Feature | Mean Absolute SHAP | Importance |
|---:|---|---:|---:|
| 1 | longest_missing_gap | 0.637417 | 9.71% |
| 2 | zero_count | 0.439888 | 6.70% |
| 3 | min_consumption | 0.416699 | 6.35% |
| 4 | spring_std | 0.369325 | 5.63% |
| 5 | longest_observed_zero_run | 0.339058 | 5.17% |
| 6 | missing_count | 0.231758 | 3.53% |
| 7 | available_count | 0.218494 | 3.33% |
| 8 | rolling_7_mean_min | 0.176809 | 2.69% |
| 9 | autumn_std | 0.171098 | 2.61% |
| 10 | observed_cv | 0.143459 | 2.19% |

The model relies on missing-data patterns,
consumption statistics, seasonal variability
and historical consumption behavior.

## 6. Local Explainability

Representative examples were selected using
the median calibrated probability within each
classification category.

| Category | Actual | Predicted | Calibrated Probability |
|---|---:|---:|---:|
| TP | 1 | 1 | 33.89% |
| TN | 0 | 0 | 2.89% |
| FP | 0 | 1 | 18.79% |
| FN | 1 | 0 | 5.86% |

These examples illustrate how multiple features
combine to produce individual model scores.

## 7. Classification Error Analysis

### False Positive vs True Negative

| Feature | Mean SHAP Difference |
|---|---:|
| longest_missing_gap | +0.473800 |
| spring_std | +0.452388 |
| autumn_std | +0.157412 |
| observed_std | +0.145441 |
| consumption_trend | +0.109117 |

### False Negative vs True Positive

| Feature | Mean SHAP Difference |
|---|---:|
| spring_std | -0.588721 |
| longest_missing_gap | -0.362729 |
| autumn_std | -0.169887 |
| autocorrelation_lag_1 | -0.142228 |
| consumption_trend | -0.132127 |

The observed differences describe associations
with classification outcomes rather than
causal explanations.

## 8. Limitations

- Missing readings may result from technical failures.
- SHAP contributions are not evidence of theft.
- Correlated features can share attribution.
- Individual explanations are illustrative.
- Raw SHAP values are not calibrated probability changes.
- Held-out analysis must not be used to retune this model.
- External validation is required before operational use.

## 9. Responsible Deployment

GridGuard AI should support inspection prioritization
and human decision-making.

A flagged consumer must not automatically be
classified as having committed electricity theft.

## 10. Conclusion

Phase 8 provides global and local explanations
for the frozen LightGBM model, verifies SHAP
additivity and investigates classification errors.

The original model, preprocessing pipeline,
calibration and decision threshold remain unchanged.

The explainability results support transparent
and responsible model evaluation.
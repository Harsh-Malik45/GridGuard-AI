# GridGuard AI — Final Model Evaluation

## 1. Project Overview

GridGuard AI is a machine learning-based electricity
theft risk-screening system designed to support
inspection prioritization using historical electricity
consumption patterns.

## 2. Final Model Configuration

| Component | Configuration |
|---|---|
| Model | LightGBM |
| Feature Strategy | All Features |
| Engineered Features | 123 |
| Processed Features | 140 |
| Imbalance Handling | SMOTE |
| Sampling Ratio | 0.25 |
| Probability Calibration | Sigmoid |
| Decision Threshold | 0.11745158 |

## 3. Dataset

| Component | Consumers |
|---|---:|
| Total Dataset | 42,372 |
| Training Dataset | 33,897 |
| Held-out Test Dataset | 8,475 |
| Actual Positive Labels | 723 |
| Actual Negative Labels | 7752 |

The held-out test dataset was not used for model
training, hyperparameter tuning or threshold selection.

## 4. Final Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 0.8274 |
| Balanced Accuracy | 0.7269 |
| Precision | 0.2710 |
| Recall | 0.6058 |
| Specificity | 0.8480 |
| F1 Score | 0.3745 |
| F2 Score | 0.4858 |
| ROC-AUC | 0.8238 |
| Average Precision | 0.4231 |
| Brier Score | 0.0622 |
| Log Loss | 0.2248 |
| MCC | 0.3227 |

## 5. Confusion Matrix

| Actual / Predicted | Normal | Theft Risk |
|---|---:|---:|
| Normal | 6574 | 1178 |
| Theft Label | 285 | 438 |

![Confusion Matrix](figures/confusion_matrix.png)

## 6. Discrimination Performance

![ROC Curve](figures/roc_curve.png)

![Precision Recall Curve](figures/precision_recall_curve.png)

## 7. Probability Calibration

| Metric | Raw | Calibrated |
|---|---:|---:|
| Brier Score | 0.063578 | 0.062199 |
| Log Loss | 0.228708 | 0.224809 |
| ECE | 0.022656 | 0.009601 |

ECE reduction: 57.62%.

![Calibration Curve](figures/calibration_curve.png)

## 8. Operational Effectiveness

- Consumers flagged: 1616
- Positive labels captured: 438
- Normal consumers flagged: 1178
- Positive labels missed: 285
- Inspection rate: 19.07%
- Positive capture rate: 60.58%
- Inspection lift: 3.18x
- Random expected positives: 137.86

![Inspection Efficiency](figures/inspection_efficiency.png)

![Cumulative Lift](figures/cumulative_lift_curve.png)

## 9. Model Limitations

- Predictions indicate risk, not confirmed electricity theft.
- False-positive cases require human verification.
- Some positive-label consumers are missed.
- The model flags more consumers to improve positive capture.
- Accuracy alone is misleading for this imbalanced dataset.
- External validation and monitoring are necessary.
- No reconstructed Phase 5 held-out baseline comparison
  was performed.

## 10. Final Conclusion

The final LightGBM model demonstrates useful discrimination
and inspection prioritization performance on the held-out
test dataset.

Compared with random consumer selection, the model achieves
approximately 3.18 times
the positive-label capture efficiency at the same inspection
budget.

The model is suitable for further application development
as a risk-screening prototype, with human oversight and
additional validation required before operational deployment.

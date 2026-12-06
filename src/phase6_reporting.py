"""Persist Phase 6 diagnostics using training-only predictions."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.phase6_experiment import evaluate_oof
from src.phase6_modeling import MODELS


def save_reports(outer, final, search_rows, phase5_oof, folder):
    """Write auditable tables and diagnostic plots for the selected experiment mode."""
    folder = Path(folder)
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    trial = pd.DataFrame(search_rows)
    scored = (trial.drop_duplicates()
              .groupby(["round", "stage", "model", "strategy", "ratio", "params"], dropna=False, sort=False)
              .average_precision.agg(["mean", "std"]).reset_index())
    experiment_oof = pd.concat([result["oof"] for result in outer], ignore_index=True)
    evaluated = experiment_oof[["row_index", "round"]].drop_duplicates()
    baseline = phase5_oof.drop(columns="round").merge(evaluated, on="row_index", validate="one_to_one")
    oof = pd.concat([baseline, experiment_oof], ignore_index=True)
    pooled, folds, variability = evaluate_oof(oof)
    final_stage = oof[oof.stage.eq("Optimized threshold")]
    from sklearn.metrics import classification_report
    classification = pd.DataFrame(classification_report(
        final_stage.actual, final_stage.prediction, labels=[0, 1],
        target_names=["Normal", "Theft-labelled"], output_dict=True, zero_division=0
    )).T
    calibration = pd.DataFrame([row for result in [*outer, final] for row in result["calibration"]])
    comparison = pooled.loc[["Phase 5 LightGBM", "Imbalance", "Tuned", "Calibrated",
                             "Optimized threshold"]].copy()
    for metric in ("Recall", "Precision", "F1", "F2", "Average_Precision", "ROC_AUC",
                   "Balanced_Accuracy", "Accuracy"):
        base = comparison.loc["Phase 5 LightGBM", metric]
        comparison[f"{metric}_delta_pp"] = 100 * (comparison[metric] - base)
        if base:
            comparison[f"{metric}_relative_pct"] = 100 * (comparison[metric] - base) / base
    for name, data in {
        "oof_predictions": oof, "candidate_fold_results": trial, "candidate_summary": scored,
        "hyperparameter_tuning": scored[scored.stage.eq("tuning")], "pooled_metrics": pooled.reset_index(),
        "outer_fold_metrics": folds, "cv_mean_std": variability.reset_index(),
        "calibration_comparison": calibration, "classification_report": classification.reset_index(),
        "threshold_comparison": pd.concat([r["threshold_table"] for r in [*outer, final]]),
        "threshold_curve": final["threshold_curve"],
        "phase5_vs_phase6": comparison.reset_index(),
    }.items():
        data.to_csv(folder / f"{name}.csv", index=False)

    def save(name, fig):
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def finish(name, ax, title, xlabel="", ylabel="", legend=False):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        if legend:
            ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.25)
        save(name, ax.figure)

    counts = final["details"]
    ax = pd.DataFrame({"Before": [counts["before_0"], counts["before_1"]],
                       "After": [counts["after_0"], counts["after_1"]]},
                      index=["Normal", "Theft-labelled"]).plot.bar(rot=0)
    finish("class_distribution", ax, "Final development class counts", ylabel="Consumers")

    inner = scored[scored["round"].eq("final")]
    for stage, filename, title in [
        ("imbalance", "imbalance_comparison", "Imbalance screening on final inner folds"),
        ("ratios", "sampling_ratios", "Sampling ratio refinement on final inner folds"),
    ]:
        data = inner[inner.stage.eq(stage)].copy()
        data["label"] = data.strategy + data.ratio.map(lambda n: "" if pd.isna(n) else f" ({n:.2f})")
        ax = data.set_index("label")["mean"].sort_values().plot.barh()
        finish(filename, ax, title, "Mean inner Average Precision")

    ax = pooled.loc[list(MODELS), "Average_Precision"].sort_values().plot.barh()
    finish("model_comparison", ax, "Default model comparison on outer evaluation rows", "Average Precision")
    _, ax = plt.subplots()
    for model, trials in inner[inner.stage.eq("tuning")].groupby("model"):
        ax.plot(np.arange(1, len(trials) + 1), trials["mean"].cummax(), "o-", label=model)
    finish("hyperparameter_search", ax, "Best score by candidate count", "Candidate", "Mean inner Average Precision", True)

    stages = ["Phase 5 LightGBM", "Imbalance", "Tuned", "Optimized threshold"]
    for kind in ("roc", "precision_recall"):
        _, ax = plt.subplots()
        for stage in stages:
            subset = oof[oof.stage.eq(stage)]
            if kind == "roc":
                x, y, _ = roc_curve(subset.actual, subset.probability)
            else:
                y, x, _ = precision_recall_curve(subset.actual, subset.probability)
            ax.plot(x, y, label=stage)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "--", color="grey")
            finish(kind, ax, "ROC curves on evaluation rows", "False positive rate", "True positive rate", True)
        else:
            finish(kind, ax, "Precision?recall trade-off on evaluation rows", "Recall", "Precision", True)

    _, reliability = plt.subplots()
    _, distribution = plt.subplots()
    for method in ("uncalibrated", "sigmoid", "isotonic"):
        subset = oof[oof.stage.eq(f"Calibration: {method}")]
        actual, pred = calibration_curve(subset.actual, subset.probability, n_bins=10)
        reliability.plot(pred, actual, "o-", label=method)
        distribution.hist(subset.probability, bins=np.linspace(0, 1, 21), histtype="step", label=method)
    reliability.plot([0, 1], [0, 1], "--", color="grey")
    finish("reliability", reliability, "Calibration reliability on outer folds", "Mean probability", "Observed positive rate", True)
    finish("probability_distribution", distribution, "Probability distributions on outer folds",
           "Predicted probability", "Consumers", True)
    brier = pooled.loc[pooled.index.str.startswith("Calibration: "), "Brier_Score"]
    brier.index = brier.index.str.replace("Calibration: ", "", regex=False)
    ax = brier.plot.bar(rot=0)
    finish("brier_scores", ax, "Calibration Brier scores on outer folds", ylabel="Brier score")

    _, ax = plt.subplots()
    curve = final["threshold_curve"]
    for name in ("Precision", "Recall", "F1", "F2", "MCC"):
        ax.plot(curve.Threshold, curve[name], label=name)
    ax.axvline(final["threshold"], linestyle="--", color="black", label="Selected threshold")
    finish("threshold_curves", ax, "Training-only threshold selection", "Threshold", "Score", True)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for stage, ax in zip(("Calibrated", "Optimized threshold"), axes):
        row = pooled.loc[stage]
        matrix = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
        ax.imshow(matrix, cmap="Blues", vmax=len(final_stage))
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, f"{count:,}", ha="center", va="center",
                    color="white" if count > len(final_stage) / 2 else "black")
        ax.set(title=stage, xlabel="Prediction", ylabel="Actual", xticks=[0, 1], yticks=[0, 1])
    save("confusion_matrices", fig)

    ax = comparison[["Precision", "Recall", "F1", "F2", "Average_Precision"]].T.plot.bar(
        figsize=(10, 5), rot=0
    )
    finish("phase5_vs_phase6", ax, "Historical baseline and Phase 6 stages", ylabel="Score", legend=True)
    ax = folds.pivot(index="round", columns="stage", values="Average_Precision")[stages].plot(marker="o")
    finish("cv_variability", ax, "Average Precision across evaluation folds", "Fold", "Average Precision", True)
    return pooled, comparison

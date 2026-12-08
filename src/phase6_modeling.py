"""Fold-local model fitting, calibration, thresholds and evaluation for Phase 6."""
from time import perf_counter

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.under_sampling import EditedNearestNeighbours, RandomUnderSampler, TomekLinks
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits



from src.feature_engineering import extract_features_in_batches


MODELS = ("LightGBM", "XGBoost", "HistGradientBoosting")
STRATEGIES = ("none", "weight", "random_over", "random_under", "smote",
              "smote_tomek", "smote_enn")
SEARCH = {
    "LightGBM": dict(n_estimators=[75, 125, 200], learning_rate=[.025, .05, .1],
                     num_leaves=[15, 31, 47], max_depth=[-1, 5, 8],
                     min_child_samples=[15, 30, 60], subsample=[.75, .9, 1.],
                     colsample_bytree=[.7, .85, 1.], reg_alpha=[0., .1, 1.],
                     reg_lambda=[0., .5, 3.]),
    "XGBoost": dict(n_estimators=[75, 125, 200], learning_rate=[.025, .05, .1],
                    max_depth=[3, 5, 7], min_child_weight=[1, 3, 8],
                    gamma=[0., .25, 1.], subsample=[.75, .9, 1.],
                    colsample_bytree=[.7, .85, 1.], reg_alpha=[0., .1, 1.],
                    reg_lambda=[1., 3., 8.]),
    "HistGradientBoosting": dict(max_iter=[75, 125, 200], learning_rate=[.025, .05, .1],
                                 max_leaf_nodes=[15, 31, 47], max_depth=[None, 5, 8],
                                 min_samples_leaf=[15, 30, 60],
                                 l2_regularization=[0., .5, 3.]),
}


def feature_preprocessor():
    """Return an unfitted Phase 5 All Features pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True,
                                  keep_empty_features=True)),
        ("variance", VarianceThreshold()),
    ])



def model_for(name, params, y, strategy, seed):
    """Use fold-specific weights and disable evaluation-driven early stopping."""

    ratio = np.count_nonzero(y == 0) / np.count_nonzero(y == 1)

    if name == "LightGBM":
        defaults = dict(
            n_estimators=150,
            learning_rate=.1,
            num_leaves=31,
            subsample_freq=1,
            verbosity=-1,
            n_jobs=2
        )

        if strategy == "weight":
            defaults["class_weight"] = {0: 1., 1: ratio}

        cls = LGBMClassifier

    elif name == "XGBoost":
        # Lazy import: required only during XGBoost training
        from xgboost import XGBClassifier

        defaults = dict(
            n_estimators=150,
            learning_rate=.1,
            max_depth=5,
            subsample=.8,
            colsample_bytree=.8,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=2
        )

        if strategy == "weight":
            defaults["scale_pos_weight"] = ratio

        cls = XGBClassifier

    elif name == "HistGradientBoosting":
        defaults = dict(
            max_iter=150,
            learning_rate=.1,
            early_stopping=False
        )

        if strategy == "weight":
            defaults["class_weight"] = {0: 1., 1: ratio}

        cls = HistGradientBoostingClassifier

    else:
        raise ValueError(f"Unknown model: {name}")

    return cls(random_state=seed, **(defaults | params))


def resample_training(X, y, strategy, ratio, names, seed):
    """Resample only fitted training inputs. Ratio is minority divided by majority."""
    if strategy in ("none", "weight"):
        return X, y
    if strategy not in STRATEGIES or not 0 < ratio <= 1:
        raise ValueError("Invalid strategy or sampling ratio")
    if np.mean(y == 1) / np.mean(y == 0) >= ratio:
        return X, y
    if strategy in ("random_over", "random_under"):
        sampler = RandomOverSampler if strategy == "random_over" else RandomUnderSampler
        return sampler(sampling_strategy=ratio, random_state=seed).fit_resample(X, y)

    # Missing flags and binary quality flags are categorical, including constant
    # flags that may have been removed by the fitted variance filter.
    binary = np.array([name.startswith("missingindicator_") for name in names])
    binary |= np.all((X == 0) | (X == 1), axis=0)
    continuous = ~binary
    if not binary.any() or not continuous.any() or np.count_nonzero(y == 1) < 2:
        raise ValueError("SMOTENC requires mixed features and at least two minority rows")
    scaler = StandardScaler()
    scaled = X.astype(np.float64, copy=True)
    scaled[:, continuous] = scaler.fit_transform(scaled[:, continuous])
    sampler = SMOTENC(categorical_features=np.flatnonzero(binary).tolist(), sampling_strategy=ratio,
                      k_neighbors=min(5, np.count_nonzero(y == 1) - 1),
                      random_state=seed)
    sampled, labels = sampler.fit_resample(scaled, y)
    if strategy == "smote_tomek":
        sampled, labels = TomekLinks(sampling_strategy="all", n_jobs=2).fit_resample(sampled, labels)
    elif strategy == "smote_enn":
        sampled, labels = EditedNearestNeighbours(sampling_strategy="all", n_jobs=2).fit_resample(
            sampled, labels
        )
    assert np.isin(sampled[:, binary], (0, 1)).all()
    sampled[:, continuous] = scaler.inverse_transform(sampled[:, continuous])
    if np.unique(labels).size != 2:
        raise ValueError("Cleaning removed a class")
    return sampled.astype(X.dtype), labels


def fit_candidate(train, labels, candidate, seed, preprocessor=None):
    """Fit preprocessing, resampling and classifier on a single training partition."""
    start = perf_counter()
    name, strategy, ratio, params = candidate
    if preprocessor is None:
        preprocessor = feature_preprocessor().fit(train)
    X = preprocessor.transform(train)
    y = np.asarray(labels)
    assert np.isfinite(X).all() and set(np.unique(y)) == {0, 1}
    names = preprocessor.get_feature_names_out()
    with threadpool_limits(limits=2):
        sampled, y_sampled = resample_training(X, y, strategy, ratio, names, seed)
        assert np.isfinite(sampled).all()
        estimator = model_for(name, params, y, strategy, seed)
        estimator.fit(model_input(estimator, sampled, names), y_sampled)
    counts = dict(before_0=int(sum(y == 0)), before_1=int(sum(y == 1)),
                  after_0=int(sum(y_sampled == 0)), after_1=int(sum(y_sampled == 1)))
    return estimator, preprocessor, counts | dict(
        train_seconds=perf_counter() - start, feature_count=len(names)
    )


def model_input(model, X, names):
    return pd.DataFrame(X, columns=names) if isinstance(model, LGBMClassifier) else X


def predict_features(model, preprocessor, features):
    """Return the probability of class 1 in the original row order."""
    X = preprocessor.transform(features)
    assert np.isfinite(X).all()
    with threadpool_limits(limits=2):
        p = model.predict_proba(model_input(model, X, preprocessor.get_feature_names_out()))[:, 1]
    assert p.shape == (len(features),) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    return p


def sigmoid_input(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrators(y, p):
    """Fit calibration on naturally distributed predictions from a disjoint partition."""
    return {
        "uncalibrated": None,
        "sigmoid": LogisticRegression().fit(sigmoid_input(p), y),
        "isotonic": IsotonicRegression(out_of_bounds="clip").fit(p, y),
    }


def calibrate(method, calibrator, p):
    if method == "uncalibrated":
        return p
    if method == "sigmoid":
        return calibrator.predict_proba(sigmoid_input(p))[:, 1]
    if method == "isotonic":
        return calibrator.predict(p)
    raise ValueError(f"Unknown calibrator: {method}")


def probability_metrics(y, p):
    """Compute ranking and calibration metrics with ten equal-width ECE bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((p[bins == b] - y[bins == b]).sum()) for b in range(10)) / len(y)
    return dict(Average_Precision=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p),
                Brier_Score=brier_score_loss(y, p), Log_Loss=log_loss(y, p), ECE=ece)


def threshold_metrics(tp, fp, tn, fn):
    """Compute both scalar evaluation metrics and vectorized threshold curves."""
    def divide(numerator, denominator):
        return np.asarray(numerator) / np.where(np.asarray(denominator) > 0, denominator, np.inf)

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    denominator = np.sqrt(np.asarray(tp + fp, dtype=float) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(Accuracy=divide(tp + tn, tp + tn + fp + fn), Precision=precision, Recall=recall,
                F1=divide(2 * tp, 2 * tp + fp + fn), F2=divide(5 * tp, 5 * tp + fp + 4 * fn),
                Specificity=specificity, FPR=1 - specificity, FNR=1 - recall,
                Balanced_Accuracy=(recall + specificity) / 2, MCC=divide(tp * tn - fp * fn, denominator),
                TP=tp, TN=tn, FP=fp, FN=fn)


def threshold_search(y, p, minimum_precision, costs=None):
    """Score every attainable operating point with the prediction rule p >= threshold."""
    y, p = np.asarray(y, dtype=np.int64), np.asarray(p)
    if not 0 < minimum_precision <= 1 or (costs is not None and
            (len(costs) != 2 or not np.isfinite(costs).all() or min(costs) < 0 or sum(costs) == 0)):
        raise ValueError("Invalid precision constraint or (FP, FN) costs")
    order = np.argsort(-p, kind="stable")
    thresholds = np.unique(np.r_[p, .5, np.nextafter(1., np.inf)])[::-1]
    count = np.searchsorted(-p[order], -thresholds, side="right")
    tp = np.r_[0, y[order].cumsum()][count]
    fp = count - tp
    curve = pd.DataFrame(dict(Threshold=thresholds) |
                         threshold_metrics(tp, fp, len(y) - y.sum() - fp, y.sum() - tp))
    choices = {"Default": curve.loc[curve.Threshold.eq(.5)].iloc[0]}
    for metric in ("F1", "F2", "MCC", "Balanced_Accuracy"):
        choices[metric] = curve.loc[curve[metric].idxmax()]
    feasible = curve[(curve.Precision >= minimum_precision) & ((curve.TP + curve.FP) > 0)]
    if not feasible.empty:
        choices["Precision_Constraint"] = feasible.loc[feasible.Recall.idxmax()]
    if costs is not None:
        curve["Cost"] = costs[0] * curve.FP + costs[1] * curve.FN
        choices["Cost"] = curve.loc[curve.Cost.idxmin()]
    comparison = pd.DataFrame(choices).T.rename_axis("Objective").reset_index()
    return curve, comparison


def evaluate_predictions(y, p, prediction):
    """Evaluate saved predictions, including fold-specific threshold decisions."""
    y, prediction = np.asarray(y), np.asarray(prediction, dtype=bool)
    tp = int(np.count_nonzero((y == 1) & prediction))
    fp = int(np.count_nonzero((y == 0) & prediction))
    return probability_metrics(y, p) | threshold_metrics(
        tp, fp, int(sum(y == 0)) - fp, int(sum(y == 1)) - tp
    )


def predict_raw(bundle, raw, mask, indicators):
    """Apply the fitted Phase 7 procedure without fitting or resampling."""
    features = extract_features_in_batches(bundle["imputer"].transform(raw), mask, indicators,
                                           verbose=False)
    if features.columns.tolist() != bundle["feature_columns"]:
        raise ValueError("Unexpected engineered feature order")
    p = predict_features(bundle["classifier"], bundle["preprocessor"], features)
    return calibrate(bundle["calibration_method"], bundle["calibrator"], p)

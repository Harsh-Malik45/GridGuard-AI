"""Nested Phase 6 experiments. This module only receives saved training rows."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split

from src.phase6_modeling import (
    MODELS, SEARCH, STRATEGIES, calibrate, evaluate_predictions, feature_preprocessor,
    fit_calibrators, fit_candidate, predict_features, predict_raw, probability_metrics,
    threshold_search,
)


def atomic_dump(value, path):
    """Replace a completed checkpoint only after serialization succeeds."""
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".pending")
    joblib.dump(value, pending, compress=3)
    pending.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Phase6Experiment:
    """Manage fold-local feature caches and resume completed candidate fits."""

    def __init__(self, prepare_fold, y, ids, columns, cache, seed, draws, ratios,
                 minimum_precision, costs, objective):
        self.prepare_fold = prepare_fold
        self.y = y
        self.ids = ids
        self.columns = columns
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.draws = draws
        self.ratios = ratios
        self.minimum_precision = minimum_precision
        self.costs = costs
        self.objective = objective
        self.search_rows = []

    def validate_fold(self, fold, train, val):
        assert np.intersect1d(train, val).size == 0
        for role, positions in (("train", train), ("val", val)):
            np.testing.assert_array_equal(fold[f"{role}_idx"], positions)
            labels = self.y.iloc[positions]
            features = fold[f"X_{role}"]
            pd.testing.assert_series_equal(fold[f"y_{role}"], labels)
            # The saved pickle has unnamed indices; the CSV calls them row_index.
            pd.testing.assert_index_equal(features.index, labels.index, check_names=False)
            pd.testing.assert_index_equal(features.index, self.ids.iloc[positions].index, check_names=False)
            assert features.shape == (len(positions), len(self.columns))
            assert features.columns.tolist() == self.columns
            assert not np.isinf(features.to_numpy()).any()

    def features(self, name, train, val, fitted=False):
        """Cache separately per split, with positional and schema checks on reload."""
        assert np.intersect1d(train, val).size == 0
        path = self.cache / f"{name}_features.joblib"
        if path.is_file():
            fold = joblib.load(path)
        else:
            print(f"Engineering features for {name}", flush=True)
            fold = self.prepare_fold(train, val, return_imputer=fitted)
            self.validate_fold(fold, train, val)
            atomic_dump(fold, path)
        self.validate_fold(fold, train, val)
        return fold

    def score(self, name, inner_folds, candidate, stage):
        model, strategy, ratio, params = candidate
        key = digest(candidate)[:24]
        scores = []
        for number, (fold, prep) in enumerate(inner_folds, 1):
            path = self.cache / f"{name}_inner{number}_{key}.joblib"
            if path.is_file():
                result = joblib.load(path)
            else:
                print(f"{name} inner {number} {stage} {model} {strategy} {ratio}", flush=True)
                classifier, prep, details = fit_candidate(
                    fold["X_train"], fold["y_train"], candidate, self.seed, prep
                )
                start = perf_counter()
                p = predict_features(classifier, prep, fold["X_val"])
                result = details | dict(
                    prediction_seconds=perf_counter() - start,
                    average_precision=average_precision_score(fold["y_val"], p),
                )
                atomic_dump(result, path)
            self.search_rows.append(dict(round=name, inner_fold=number, stage=stage,
                                         model=model, strategy=strategy, ratio=ratio,
                                         params=json.dumps(params, sort_keys=True)) | result)
            scores.append(result["average_precision"])
        return float(np.mean(scores))

    def partition(self, available):
        """Reserve disjoint 10% calibration fit, selection and threshold partitions."""
        development, reserve = train_test_split(available, test_size=.30,
                                                stratify=self.y.iloc[available],
                                                random_state=self.seed)
        calibration, reserve = train_test_split(reserve, test_size=2 / 3,
                                                stratify=self.y.iloc[reserve],
                                                random_state=self.seed)
        selection, threshold = train_test_split(reserve, test_size=.5,
                                                 stratify=self.y.iloc[reserve],
                                                 random_state=self.seed)
        assert len(np.unique(np.r_[development, calibration, selection, threshold])) == len(available)
        return development, calibration, selection, threshold

    def select_candidate(self, name, development):
        """Screen models, screen imbalance, refine ratios, then tune all models."""
        splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=self.seed)
        inner_folds = []
        for number, (a, b) in enumerate(splitter.split(development, self.y.iloc[development]), 1):
            fold = self.features(f"{name}_inner{number}", development[a], development[b])
            preprocessing = feature_preprocessor().fit(fold["X_train"])
            inner_folds.append((fold, preprocessing))

        def score(candidate, stage):
            return self.score(name, inner_folds, candidate, stage)

        baselines = [(m, "none", None, {}) for m in MODELS]
        baseline_scores = [(score(c, "baseline"), c) for c in baselines]
        best_baseline = max(baseline_scores, key=lambda row: row[0])[1]
        screened = [(score(c, "imbalance"), c) for c in [
            (best_baseline[0], strategy, None if strategy in ("none", "weight") else .50, {})
            for strategy in STRATEGIES
        ]]
        ranked_sampling = sorted(
            (row for row in screened if row[1][2] is not None),
            key=lambda row: row[0], reverse=True
        )
        for _, (model, strategy, _, params) in ranked_sampling[:2]:
            for ratio in self.ratios:
                candidate = model, strategy, ratio, params
                screened.append((score(candidate, "ratios"), candidate))
        imbalance = max(screened, key=lambda row: row[0])[1]

        tuned = []
        for model in MODELS:
            policies = [("none", None), ("weight", None), imbalance[1:3]]
            policies = list(dict.fromkeys(policies))
            space = SEARCH[model] | {"imbalance_policy": list(range(len(policies)))}
            default = model, *imbalance[1:3], {}
            tuned.extend([(score(default, "tuning"), default),
                          (score((model, "none", None, {}), "tuning"), (model, "none", None, {}))])
            for params in ParameterSampler(space, n_iter=self.draws, random_state=self.seed):
                strategy, ratio = policies[params.pop("imbalance_policy")]
                candidate = model, strategy, ratio, params
                tuned.append((score(candidate, "tuning"), candidate))
        model = max(tuned, key=lambda row: row[0])[1]
        return imbalance, model

    def run_round(self, name, available, evaluation=None):
        """Select all components before scoring a disjoint outer evaluation fold."""
        start = perf_counter()
        checkpoint = self.cache / f"{name}_round.joblib"
        if checkpoint.is_file():
            result, search_rows = joblib.load(checkpoint)
            self.search_rows.extend(search_rows)
            print(f"Resumed completed round {name}", flush=True)
            return result
        first_row = len(self.search_rows)
        development, cal_fit, cal_select, threshold_rows = self.partition(available)
        imbalance, candidate = self.select_candidate(name, development)
        reserve = np.r_[cal_fit, cal_select, threshold_rows]
        validation = reserve if evaluation is None else np.r_[reserve, evaluation]
        fold = self.features(f"{name}_development", development, validation, fitted=True)
        train = fold["X_train"]
        labels = fold["y_train"]
        prep = feature_preprocessor().fit(train)
        fitted, prep, details = fit_candidate(train, labels, candidate, self.seed, prep)
        holdout = fold["X_val"]
        a, b = len(cal_fit), len(cal_fit) + len(cal_select)
        c = len(reserve)
        probabilities = predict_features(fitted, prep, holdout.iloc[:c])
        calibrators = fit_calibrators(self.y.iloc[cal_fit], probabilities[:a])
        calibration_rows = []
        for method, calibrator in calibrators.items():
            p = calibrate(method, calibrator, probabilities[a:b])
            calibration_rows.append(dict(round=name, method=method) |
                                    probability_metrics(self.y.iloc[cal_select], p))
        method = min(calibration_rows, key=lambda row: row["Brier_Score"])["method"]
        p_threshold = calibrate(method, calibrators[method], probabilities[b:c])
        curve, table = threshold_search(self.y.iloc[threshold_rows], p_threshold,
                                        self.minimum_precision, self.costs)
        selected = table.loc[table.Objective.eq(self.objective), "Threshold"]
        if selected.empty:
            raise ValueError(f"Objective {self.objective} is unavailable in {name}")
        threshold = float(selected.iloc[0])
        result = dict(calibration=calibration_rows, threshold_table=table.assign(round=name),
                      threshold_curve=curve, candidate=candidate, method=method, threshold=threshold,
                      details=details)
        if evaluation is not None:
            eval_X = holdout.iloc[c:]
            y_eval = self.y.iloc[evaluation].to_numpy()
            eval_p = predict_features(fitted, prep, eval_X)
            calibrated = calibrate(method, calibrators[method], eval_p)

            def row(stage, p, cutoff):
                assert p.shape == y_eval.shape and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
                return pd.DataFrame(dict(round=name, stage=stage, row_index=eval_X.index,
                                         actual=y_eval, probability=p, threshold=cutoff,
                                         prediction=(p >= cutoff).astype(int)))

            oof = [row("Tuned", eval_p, .5), row("Calibrated", calibrated, .5),
                   row("Optimized threshold", calibrated, threshold)]
            for stage, other in [("Imbalance", imbalance)] + [
                (m, (m, "none", None, {})) for m in MODELS
            ]:
                model, _, _ = fit_candidate(train, labels, other, self.seed, prep)
                oof.append(row(stage, predict_features(model, prep, eval_X), .5))
            for label, calibrator in calibrators.items():
                oof.append(row(f"Calibration: {label}", calibrate(label, calibrator, eval_p), .5))
            result["oof"] = pd.concat(oof, ignore_index=True)
        else:
            result["bundle"] = dict(
                classifier=fitted, preprocessor=prep, imputer=fold["imputer"],
                feature_columns=self.columns, processed_columns=prep.get_feature_names_out().tolist(),
                calibration_method=method, calibrator=calibrators[method], threshold=threshold,
                model=candidate[0], strategy=candidate[1], ratio=candidate[2], hyperparameters=candidate[3],
                model_parameters=fitted.get_params(), random_state=self.seed, held_out_test_used=False,
            )
            # Natural, disjoint rows for serialization/inference checks.
            probes = threshold_rows[:12]
            result["probes"] = probes, p_threshold[:len(probes)]
        result["runtime_seconds"] = perf_counter() - start
        atomic_dump((result, self.search_rows[first_row:]), checkpoint)
        return result


def load_phase5_oof(path, y):
    """Load the exact historical LightGBM All Features predictions for comparison."""
    table = pd.read_pickle(path)
    table = table.loc[(table.Model == "LightGBM") & (table.Feature_Strategy == "All Features")]
    result = table.rename(columns=dict(Row_Index="row_index", Actual="actual", Prediction="prediction",
                                       Probability="probability", Fold="round"))
    result = result.assign(stage="Phase 5 LightGBM", threshold=.5,
                           round=result["round"].map(lambda n: f"outer{n}"))
    assert len(result) == len(y) and result.row_index.is_unique
    np.testing.assert_array_equal(result.actual, y.loc[result.row_index.to_numpy()])
    return result[["round", "stage", "row_index", "actual", "probability", "threshold", "prediction"]]


def evaluate_oof(oof):
    """Report pooled metrics and mean/sample standard deviation across folds."""
    def metrics(frame):
        return evaluate_predictions(frame.actual, frame.probability, frame.prediction)

    for _, frame in oof.groupby("stage"):
        assert frame.row_index.is_unique
    pooled = pd.DataFrame({stage: metrics(frame) for stage, frame in oof.groupby("stage")}).T
    pooled.index.name = "stage"
    groups = [dict(stage=stage, round=round_name) | metrics(frame)
              for (stage, round_name), frame in oof.groupby(["stage", "round"])]
    folds = pd.DataFrame(groups)
    variability = folds.drop(columns="round").groupby("stage").agg(["mean", "std"])
    variability.columns = [f"{metric}_{stat}" for metric, stat in variability.columns]
    return pooled, folds, variability


def verify_saved_bundle(path, raw, mask, indicators, probes, expected):
    """Exercise the actual serialized raw-input inference pipeline."""
    bundle = joblib.load(path)
    p = predict_raw(bundle, raw.iloc[probes], mask.iloc[probes], indicators.iloc[probes])
    np.testing.assert_allclose(p, expected, atol=1e-8, rtol=1e-6)
    np.testing.assert_array_equal(p >= bundle["threshold"], expected >= bundle["threshold"])
    return bundle

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import (
    INFERENCE_BUNDLE_PATH,
    EXPECTED_READINGS,
    EXPECTED_ENGINEERED_FEATURES,
    EXPECTED_PROCESSED_FEATURES,
    FROZEN_THRESHOLD,
    CALIBRATION_METHOD,
)


REQUIRED_COMPONENTS = (
    "classifier",
    "preprocessor",
    "imputer",
    "feature_columns",
    "processed_columns",
    "calibration_method",
    "calibrator",
    "threshold",
)


def validate_bundle(bundle):

    """Validate the frozen inference bundle."""

    if not isinstance(bundle, dict):
        raise TypeError(
            "Inference bundle must be a dictionary."
        )

    missing_components = [
        key for key in REQUIRED_COMPONENTS
        if key not in bundle
    ]

    if missing_components:
        raise ValueError(
            f"Missing components: {missing_components}"
        )

    if any(bundle[key] is None for key in REQUIRED_COMPONENTS):
        raise ValueError(
            "Inference bundle contains empty components."
        )

    if len(bundle["feature_columns"]) != EXPECTED_ENGINEERED_FEATURES:
        raise ValueError(
            "Engineered feature count mismatch."
        )

    if len(bundle["processed_columns"]) != EXPECTED_PROCESSED_FEATURES:
        raise ValueError(
            "Processed feature count mismatch."
        )

    if not np.isclose(
        float(bundle["threshold"]),
        FROZEN_THRESHOLD,
        rtol=0,
        atol=1e-12
    ):
        raise ValueError(
            "Frozen threshold mismatch."
        )

    if str(bundle["calibration_method"]).lower() != CALIBRATION_METHOD:
        raise ValueError(
            "Calibration method mismatch."
        )

    imputer = bundle["imputer"]

    if not hasattr(imputer, "columns_"):
        raise ValueError(
            "Fitted imputer date schema missing."
        )

    dates = imputer.columns_

    if not isinstance(dates, pd.DatetimeIndex):
        raise ValueError(
            "Invalid consumption date schema."
        )

    if len(dates) != EXPECTED_READINGS:
        raise ValueError(
            "Consumption date count mismatch."
        )

    if not dates.is_unique:
        raise ValueError(
            "Duplicate consumption dates."
        )

    if not dates.is_monotonic_increasing:
        raise ValueError(
            "Consumption dates are not ordered."
        )

    classifier = bundle["classifier"]

    if not callable(getattr(classifier, "predict_proba", None)):
        raise ValueError(
            "Classifier does not support probabilities."
        )

    if classifier.n_features_in_ != EXPECTED_PROCESSED_FEATURES:
        raise ValueError(
            "Classifier feature count mismatch."
        )

    return True


@lru_cache(maxsize=1)
def load_model_bundle():

    """Load and cache the trusted frozen model."""

    if not INFERENCE_BUNDLE_PATH.is_file():
        raise FileNotFoundError(
            f"Model bundle not found: "
            f"{INFERENCE_BUNDLE_PATH}"
        )

    bundle = joblib.load(
        INFERENCE_BUNDLE_PATH
    )

    validate_bundle(bundle)

    return bundle


def get_model_info():

    """Return model configuration information."""

    bundle = load_model_bundle()

    imputer = bundle["imputer"]

    return {
        "model": type(bundle["classifier"]).__name__,

        "engineered_features": len(
            bundle["feature_columns"]
        ),

        "processed_features": len(
            bundle["processed_columns"]
        ),

        "calibration_method": bundle[
            "calibration_method"
        ],

        "decision_threshold": float(
            bundle["threshold"]
        ),

        "required_readings": len(
            imputer.columns_
        ),

        "start_date": str(
            imputer.columns_.min().date()
        ),

        "end_date": str(
            imputer.columns_.max().date()
        ),

        "minimum_observed_readings": int(
            imputer.minimum_observed
        )
    }
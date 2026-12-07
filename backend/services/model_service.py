import json

import pandas as pd

from src.inference.model_loader import (
    load_model_bundle,
    get_model_info
)

from src.inference.validation import (
    get_expected_dates
)

from backend.config import (
    MODEL_RUN_ID,
    FINAL_METRICS_PATH,
    CALIBRATION_SUMMARY_PATH,
    OPERATIONAL_ANALYSIS_PATH,
    GLOBAL_SHAP_PATH,
    GROUP_SHAP_PATH,
    BENCHMARK_SUMMARY_PATH,
    MAX_BULK_CONSUMERS,
    MAX_UPLOAD_SIZE_MB,
    PREDICTION_DISCLAIMER
)


def read_json_artifact(path):
    """Read a saved JSON report."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Required artifact not found: {path.name}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv_artifact(path):
    """Read a saved CSV report."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Required artifact not found: {path.name}"
        )

    data = pd.read_csv(path)

    # Convert missing values into JSON-compatible nulls
    data = data.astype(object).where(
        pd.notna(data), None
    )

    return data.to_dict(orient="records")


def fetch_model_information():
    """Return frozen model information."""

    information = get_model_info()

    return {
        "run_id": MODEL_RUN_ID,
        **information,
        "disclaimer": PREDICTION_DISCLAIMER
    }


def fetch_input_schema():
    """Return the required consumption input schema."""

    dates = get_expected_dates()

    bundle = load_model_bundle()

    return {
        "required_readings": len(dates),

        "start_date": dates.min().strftime("%Y-%m-%d"),

        "end_date": dates.max().strftime("%Y-%m-%d"),

        "date_format": "YYYY-MM-DD",

        "required_dates": dates.strftime(
            "%Y-%m-%d"
        ).tolist(),

        "minimum_observed_readings": int(
            bundle["imputer"].minimum_observed
        ),

        "missing_values_allowed": True,

        "negative_values_allowed": False,

        "max_bulk_consumers": MAX_BULK_CONSUMERS,

        "max_upload_size_mb": MAX_UPLOAD_SIZE_MB
    }


def fetch_model_performance():
    """Return held-out evaluation results."""

    return {
        "evaluation_type": "Held-out test evaluation",

        "metrics": read_json_artifact(
            FINAL_METRICS_PATH
        ),

        "calibration": read_json_artifact(
            CALIBRATION_SUMMARY_PATH
        ),

        "operational_analysis": read_json_artifact(
            OPERATIONAL_ANALYSIS_PATH
        ),

        "disclaimer": PREDICTION_DISCLAIMER
    }


def fetch_feature_importance():
    """Return global SHAP feature importance."""

    return {
        "method": "SHAP",

        "global_importance": read_csv_artifact(
            GLOBAL_SHAP_PATH
        ),

        "group_importance": read_csv_artifact(
            GROUP_SHAP_PATH
        ),

        "disclaimer": (
            "Feature importance explains model behavior, "
            "not causation or confirmed electricity theft."
        )
    }


def fetch_benchmark_results():
    """Return local inference benchmark results."""

    return read_json_artifact(
        BENCHMARK_SUMMARY_PATH
    )
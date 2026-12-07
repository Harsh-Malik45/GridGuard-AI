import numpy as np
import pandas as pd

from src.inference.model_loader import (
    load_model_bundle
)

from src.inference.pipeline import (
    predict_single_consumer,
    predict_bulk_consumers
)

from src.inference.validation import (
    prepare_consumption_input
)

from src.inference.explainer import (
    explain_consumer
)

from backend.config import (
    MAX_BULK_CONSUMERS,
    DEFAULT_TOP_FEATURES,
    MAX_TOP_FEATURES
)


def dataframe_to_records(data):
    """Convert prediction results to JSON-safe records."""

    output = data.copy()

    output.index.name = "consumer_id"

    output = output.reset_index()

    output["consumer_id"] = (
        output["consumer_id"].astype(str)
    )

    output = output.astype(object).where(
        pd.notna(output), None
    )

    return output.to_dict(orient="records")


def run_single_prediction(data):
    """Execute single-consumer inference."""

    results = predict_single_consumer(data)

    return dataframe_to_records(results)[0]


def run_bulk_prediction(data):
    """Execute bulk-consumer inference."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if len(data) > MAX_BULK_CONSUMERS:
        raise ValueError(
            f"Maximum {MAX_BULK_CONSUMERS} "
            "consumers allowed per request."
        )

    results = predict_bulk_consumers(data)

    summary = {
        "total_consumers": int(len(results)),

        "flagged_consumers": int(
            results["status"]
            .eq("Flagged for Inspection")
            .sum()
        ),

        "not_flagged_consumers": int(
            results["status"]
            .eq("Not Flagged")
            .sum()
        ),

        "insufficient_data_consumers": int(
            results["status"]
            .eq("Insufficient Data")
            .sum()
        )
    }

    return {
        "summary": summary,
        "predictions": dataframe_to_records(results)
    }


def run_consumer_explanation(
    data,
    top_n=DEFAULT_TOP_FEATURES
):
    """Generate an individual SHAP explanation."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if len(data) != 1:
        raise ValueError(
            "Exactly one consumer is required."
        )

    if not 1 <= top_n <= MAX_TOP_FEATURES:
        raise ValueError(
            f"top_n must be between 1 and "
            f"{MAX_TOP_FEATURES}."
        )

    raw, mask, indicators = (
        prepare_consumption_input(data)
    )

    if raw.lt(0).any().any():
        raise ValueError(
            "Negative consumption readings "
            "are not allowed."
        )

    if indicators["insufficient_data"].any():
        raise ValueError(
            "Insufficient data for explanation."
        )

    bundle = load_model_bundle()

    explanation = explain_consumer(
        bundle=bundle,
        raw=raw,
        mask=mask,
        indicators=indicators,
        top_n=top_n
    )

    return {
        "consumer_id": str(raw.index[0]),
        **explanation
    }
import numpy as np
import pandas as pd

from src.phase6_modeling import predict_raw

from .config import (
    FLAGGED_LABEL,
    NORMAL_LABEL,
    MODEL_DISCLAIMER
)

from .model_loader import load_model_bundle

from .validation import prepare_consumption_input


def predict_consumers(data):

    """Generate predictions for one or multiple consumers."""

    bundle = load_model_bundle()

    threshold = float(bundle["threshold"])

    raw_data, missing_mask, indicators = (
        prepare_consumption_input(data)
    )

    # Reject negative consumption readings
    if raw_data.lt(0).any().any():

        raise ValueError(
            "Negative consumption readings are not allowed."
        )

    # Identify consumers with sufficient observations
    eligible = indicators["insufficient_data"].eq(0)

    eligible_index = indicators.index[eligible]

    # Initialize prediction results
    results = pd.DataFrame(index=raw_data.index)

    results["risk_probability"] = np.nan

    results["prediction"] = pd.Series(
        pd.NA,
        index=raw_data.index,
        dtype="Int64"
    )

    results["decision_threshold"] = threshold

    results["status"] = "Insufficient Data"

    results["available_readings"] = (
        indicators["available_count"]
    )

    results["missing_readings"] = (
        indicators["missing_count"]
    )

    results["missing_percentage"] = (
        indicators["missing_percentage"]
    )

    # Predict only eligible consumers
    if len(eligible_index) > 0:

        probabilities = predict_raw(
            bundle,
            raw_data.loc[eligible_index],
            missing_mask.loc[eligible_index],
            indicators.loc[eligible_index]
        )

        probabilities = np.asarray(
            probabilities,
            dtype=float
        ).reshape(-1)

        # Verify model output
        if len(probabilities) != len(eligible_index):

            raise ValueError(
                "Prediction count mismatch."
            )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Invalid model probabilities."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):

            raise ValueError(
                "Probabilities outside valid range."
            )

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.loc[
            eligible_index,
            "risk_probability"
        ] = probabilities

        results.loc[
            eligible_index,
            "prediction"
        ] = predictions

        results.loc[
            eligible_index,
            "status"
        ] = np.where(
            predictions == 1,
            FLAGGED_LABEL,
            NORMAL_LABEL
        )

    results["disclaimer"] = MODEL_DISCLAIMER

    return results


def predict_single_consumer(data):

    """Generate a prediction for exactly one consumer."""

    if not isinstance(data, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if len(data) != 1:

        raise ValueError(
            "Single prediction requires exactly one consumer."
        )

    return predict_consumers(data)


def predict_bulk_consumers(data):

    """Generate predictions for multiple consumers."""

    return predict_consumers(data)
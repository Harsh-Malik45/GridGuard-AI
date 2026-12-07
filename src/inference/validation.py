import numpy as np
import pandas as pd

from .model_loader import load_model_bundle


INDICATOR_COLUMNS = [
    "missing_count",
    "missing_percentage",
    "available_count",
    "zero_count",
    "zero_percentage",
    "all_missing",
    "insufficient_data"
]


def get_expected_dates():

    """Return the frozen consumption date schema."""

    bundle = load_model_bundle()

    return bundle["imputer"].columns_.copy()


def validate_consumption_data(data):

    """Validate and standardize raw consumption data."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Consumption data must be a pandas DataFrame."
        )

    if data.empty:
        raise ValueError(
            "Consumption data cannot be empty."
        )

    if not data.index.is_unique:
        raise ValueError(
            "Duplicate consumer identifiers detected."
        )

    validated = data.copy()

    expected_dates = get_expected_dates()

    if validated.shape[1] != len(expected_dates):
        raise ValueError(
            f"Expected {len(expected_dates)} daily readings, "
            f"received {validated.shape[1]}."
        )

    try:
        validated.columns = pd.to_datetime(
            validated.columns,
            errors="raise"
        )

    except (ValueError, TypeError) as error:

        raise ValueError(
            "Invalid consumption date columns."
        ) from error

    if not validated.columns.is_unique:
        raise ValueError(
            "Duplicate consumption dates detected."
        )

    missing_dates = expected_dates.difference(
        validated.columns
    )

    unexpected_dates = validated.columns.difference(
        expected_dates
    )

    if len(missing_dates) or len(unexpected_dates):
        raise ValueError(
            "Consumption date schema mismatch."
        )

    # Restore the exact training column order
    validated = validated.reindex(
        columns=expected_dates
    )

    try:

        validated = validated.apply(
            pd.to_numeric,
            errors="raise"
        ).astype(float)

    except (ValueError, TypeError) as error:

        raise ValueError(
            "Consumption readings must be numeric or missing."
        ) from error

    if np.isinf(validated.to_numpy()).any():
        raise ValueError(
            "Infinite consumption readings are not allowed."
        )

    return validated


def generate_missing_indicators(raw_data):

    """Generate indicators before frozen imputation."""

    bundle = load_model_bundle()

    minimum_observed = (
        bundle["imputer"].minimum_observed
    )

    total_readings = raw_data.shape[1]

    missing_mask = raw_data.isna()

    missing_count = missing_mask.sum(axis=1)

    available_count = (
        total_readings - missing_count
    )

    zero_count = raw_data.eq(0).sum(axis=1)

    zero_percentage = (
        zero_count
        / available_count.replace(0, np.nan)
    ).fillna(0) * 100

    indicators = pd.DataFrame({

        "missing_count":
            missing_count.astype(int),

        "missing_percentage":
            missing_count / total_readings * 100,

        "available_count":
            available_count.astype(int),

        "zero_count":
            zero_count.astype(int),

        "zero_percentage":
            zero_percentage,

        "all_missing":
            (available_count == 0).astype(int),

        "insufficient_data":
            (available_count < minimum_observed).astype(int)

    }, index=raw_data.index)

    return missing_mask, indicators[INDICATOR_COLUMNS]


def prepare_consumption_input(data):

    """Complete production input preparation."""

    raw_data = validate_consumption_data(data)

    missing_mask, indicators = (
        generate_missing_indicators(raw_data)
    )

    return raw_data, missing_mask, indicators
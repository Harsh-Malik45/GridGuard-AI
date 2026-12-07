from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from backend.main import app
from backend.config import FROZEN_THRESHOLD


# ----------------------------------------
# Project paths
# ----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "phase7"
    / "predictions"
    / "held_out_test_predictions.csv"
)


# ----------------------------------------
# Prepare flagged consumer sample
# ----------------------------------------

def prepare_flagged_sample():

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    X_test = pd.read_pickle(
        DATA_DIR / "X_test.pkl.gz"
    )

    missing_mask = pd.read_pickle(
        DATA_DIR / "test_missing_mask.pkl.gz"
    )

    # Verify alignment
    assert X_test.index.is_unique

    assert X_test.index.equals(
        missing_mask.index
    )

    assert X_test.columns.equals(
        missing_mask.columns
    )

    assert missing_mask.shape == X_test.shape

    # Restore original missing readings
    X_test_raw = X_test.mask(
        missing_mask.astype(bool)
    )

    # Find consumers previously flagged
    flagged = predictions[
        predictions["prediction"] == 1
    ].copy()

    # Exclude insufficient-data consumers
    available_counts = (
        X_test_raw.notna().sum(axis=1)
    )

    eligible_indices = available_counts[
        available_counts >= 30
    ].index

    flagged = flagged[
        flagged["row_index"].isin(
            eligible_indices
        )
    ]

    assert not flagged.empty

    # Select a previously flagged sample
    sample = flagged.sort_values(
        "calibrated_probability",
        ascending=False
    ).iloc[0]

    row_index = int(
        sample["row_index"]
    )

    consumption = X_test_raw.loc[
        row_index
    ]

    readings = {
        date.strftime("%Y-%m-%d"): (
            None
            if pd.isna(value)
            else float(value)
        )
        for date, value in consumption.items()
    }

    # Use a synthetic consumer identifier
    payload = {
        "consumer_id": "FLAGGED_TEST_001",
        "readings": readings
    }

    expected_probability = float(
        sample["calibrated_probability"]
    )

    return payload, expected_probability


# ----------------------------------------
# Flagged prediction API test
# ----------------------------------------

def test_flagged_consumer_prediction():

    payload, expected_probability = (
        prepare_flagged_sample()
    )

    with TestClient(app) as client:

        response = client.post(
            "/predict",
            json=payload
        )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1

    assert (
        result["status"]
        == "Flagged for Inspection"
    )

    assert (
        result["risk_probability"]
        >= FROZEN_THRESHOLD
    )

    assert result["risk_probability"] == pytest.approx(
        expected_probability,
        abs=1e-8
    )

    assert result["consumer_id"] == (
        "FLAGGED_TEST_001"
    )

    print("\nFlagged consumer verification")

    print(
        "Expected probability:",
        expected_probability
    )

    print(
        "API probability:",
        result["risk_probability"]
    )

    print(
        "Decision threshold:",
        result["decision_threshold"]
    )

    print(
        "Prediction:",
        result["prediction"]
    )

    print(
        "Status:",
        result["status"]
    )

    print(
        "Available readings:",
        result["available_readings"]
    )

    print(
        "Missing readings:",
        result["missing_readings"]
    )

    print(
        "Probability difference:",
        abs(
            expected_probability
            - result["risk_probability"]
        )
    )

    print(
        "Flagged prediction verified successfully!"
    )
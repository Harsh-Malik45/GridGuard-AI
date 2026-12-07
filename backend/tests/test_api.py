import copy
import io

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from backend.main import app

from backend.config import (
    FROZEN_THRESHOLD,
    MAX_BULK_CONSUMERS,
    MAX_UPLOAD_BYTES
)

from src.inference.validation import (
    get_expected_dates
)


# ========================================
# Test fixtures
# ========================================

@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture(scope="module")
def dates():

    return get_expected_dates().strftime(
        "%Y-%m-%d"
    ).tolist()


@pytest.fixture
def valid_payload(dates):

    rng = np.random.default_rng(42)

    readings = rng.uniform(
        5, 25, len(dates)
    ).round(2)

    return {
        "consumer_id": "TEST_001",
        "readings": {
            date: float(value)
            for date, value in zip(
                dates, readings
            )
        }
    }


@pytest.fixture
def bulk_dataframe(dates):

    rng = np.random.default_rng(42)

    readings = rng.uniform(
        5, 25, (5, len(dates))
    ).round(2)

    # Missing readings
    readings[1, :100] = np.nan

    # Insufficient data
    readings[4, 10:] = np.nan

    data = pd.DataFrame(
        readings,
        columns=dates
    )

    data.insert(
        0,
        "consumer_id",
        [
            f"TEST_{i:03d}"
            for i in range(1, 6)
        ]
    )

    return data


def upload_csv(client, data):

    content = data.to_csv(
        index=False
    ).encode("utf-8")

    return client.post(
        "/predict-bulk",
        files={
            "file": (
                "test.csv",
                content,
                "text/csv"
            )
        }
    )


# ========================================
# 1. General and health APIs
# ========================================

def test_root(client):

    response = client.get("/")

    assert response.status_code == 200

    assert (
        response.json()["application"]
        == "GridGuard AI"
    )


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["model_loaded"] is True


# ========================================
# 2. Model information APIs
# ========================================

def test_model_info(client):

    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == "LGBMClassifier"

    assert data["engineered_features"] == 123

    assert data["processed_features"] == 140

    assert data["calibration_method"] == "sigmoid"

    assert data["decision_threshold"] == pytest.approx(
        FROZEN_THRESHOLD
    )


def test_input_schema(client):

    response = client.get("/schema")

    assert response.status_code == 200

    data = response.json()

    assert data["required_readings"] == 1034

    assert len(data["required_dates"]) == 1034

    assert data["minimum_observed_readings"] == 30


def test_model_performance(client):

    response = client.get(
        "/model-performance"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["metrics"]["test_consumers"] == 8475

    assert 0 <= data["metrics"]["roc_auc"] <= 1


def test_feature_importance(client):

    response = client.get(
        "/feature-importance"
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["global_importance"]) == 140

    assert len(data["group_importance"]) == 560


def test_benchmarks(client):

    response = client.get("/benchmarks")

    assert response.status_code == 200

    assert response.json()["peak_throughput"] > 0


# ========================================
# 3. Single prediction tests
# ========================================

def test_single_prediction(
    client,
    valid_payload
):

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["consumer_id"] == "TEST_001"

    assert 0 <= data["risk_probability"] <= 1

    assert data["prediction"] in [0, 1]

    assert data["available_readings"] == 1034

    assert data["missing_readings"] == 0

    expected_prediction = int(
        data["risk_probability"]
        >= FROZEN_THRESHOLD
    )

    assert data["prediction"] == expected_prediction

    expected_status = (
        "Flagged for Inspection"
        if expected_prediction == 1
        else "Not Flagged"
    )

    assert data["status"] == expected_status


def test_prediction_reproducibility(
    client,
    valid_payload
):

    first = client.post(
        "/predict",
        json=valid_payload
    )

    second = client.post(
        "/predict",
        json=valid_payload
    )

    assert first.status_code == 200

    assert second.status_code == 200

    assert first.json() == second.json()


def test_missing_readings(
    client,
    valid_payload,
    dates
):

    for date in dates[:100]:

        valid_payload["readings"][date] = None

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["missing_readings"] == 100

    assert data["available_readings"] == 934


def test_insufficient_readings(
    client,
    valid_payload,
    dates
):

    for date in dates[10:]:

        valid_payload["readings"][date] = None

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "Insufficient Data"

    assert data["risk_probability"] is None

    assert data["prediction"] is None


def test_all_missing_readings(
    client,
    valid_payload,
    dates
):

    valid_payload["readings"] = {
        date: None
        for date in dates
    }

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "Insufficient Data"

    assert data["available_readings"] == 0

    assert data["risk_probability"] is None


# ========================================
# 4. Invalid JSON request tests
# ========================================

def test_missing_date(
    client,
    valid_payload,
    dates
):

    del valid_payload["readings"][dates[0]]

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422


def test_wrong_date_schema(
    client,
    valid_payload,
    dates
):

    value = valid_payload["readings"].pop(
        dates[0]
    )

    valid_payload["readings"]["2026-01-01"] = value

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422


def test_negative_reading(
    client,
    valid_payload,
    dates
):

    valid_payload["readings"][dates[0]] = -10

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422


def test_non_numeric_reading(
    client,
    valid_payload,
    dates
):

    valid_payload["readings"][dates[0]] = "invalid"

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422


def test_empty_consumer_id(
    client,
    valid_payload
):

    valid_payload["consumer_id"] = "   "

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422


def test_empty_request(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


def test_unexpected_request_field(
    client,
    valid_payload
):

    valid_payload["unknown_field"] = "invalid"

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422


# ========================================
# 5. Bulk prediction tests
# ========================================

def test_bulk_prediction(
    client,
    bulk_dataframe
):

    response = upload_csv(
        client,
        bulk_dataframe
    )

    assert response.status_code == 200

    data = response.json()

    summary = data["summary"]

    assert summary["total_consumers"] == 5

    assert summary["insufficient_data_consumers"] == 1

    assert len(data["predictions"]) == 5

    assert (
        summary["flagged_consumers"]
        + summary["not_flagged_consumers"]
        + summary["insufficient_data_consumers"]
        == 5
    )

    last = data["predictions"][-1]

    assert last["risk_probability"] is None

    assert last["prediction"] is None


def test_bulk_duplicate_consumer(
    client,
    bulk_dataframe
):

    bulk_dataframe.loc[
        1, "consumer_id"
    ] = bulk_dataframe.loc[
        0, "consumer_id"
    ]

    response = upload_csv(
        client,
        bulk_dataframe
    )

    assert response.status_code == 422


def test_bulk_missing_column(
    client,
    bulk_dataframe,
    dates
):

    bulk_dataframe = bulk_dataframe.drop(
        columns=[dates[0]]
    )

    response = upload_csv(
        client,
        bulk_dataframe
    )

    assert response.status_code == 422


def test_bulk_empty_csv(client):

    response = client.post(
        "/predict-bulk",
        files={
            "file": (
                "empty.csv",
                b"",
                "text/csv"
            )
        }
    )

    assert response.status_code == 422


def test_bulk_invalid_file_type(client):

    response = client.post(
        "/predict-bulk",
        files={
            "file": (
                "invalid.txt",
                b"invalid data",
                "text/plain"
            )
        }
    )

    assert response.status_code == 415


def test_bulk_negative_reading(
    client,
    bulk_dataframe,
    dates
):

    bulk_dataframe.loc[0, dates[0]] = -5

    response = upload_csv(
        client,
        bulk_dataframe
    )

    assert response.status_code == 422


def test_bulk_upload_size_limit(client):

    content = b"x" * (
        MAX_UPLOAD_BYTES + 1
    )

    response = client.post(
        "/predict-bulk",
        files={
            "file": (
                "large.csv",
                content,
                "text/csv"
            )
        }
    )

    assert response.status_code == 413


def test_bulk_consumer_limit(
    client,
    dates
):

    data = pd.DataFrame(
        np.ones(
            (
                MAX_BULK_CONSUMERS + 1,
                len(dates)
            )
        ),
        columns=dates
    )

    data.insert(
        0,
        "consumer_id",
        [
            f"TEST_{i}"
            for i in range(len(data))
        ]
    )

    response = upload_csv(
        client,
        data
    )

    assert response.status_code == 422


# ========================================
# 6. SHAP explanation tests
# ========================================

def test_shap_explanation(
    client,
    valid_payload
):

    payload = {
        **valid_payload,
        "top_n": 10
    }

    response = client.post(
        "/explain",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_features"] == 140

    assert len(data["top_features"]) == 10

    assert data["additivity_error"] < 1e-6

    assert data["explanation_space"] == "raw_model_score"

    assert data["raw_model_score"] == pytest.approx(
        data["reconstructed_score"],
        abs=1e-6
    )


def test_shap_custom_top_n(
    client,
    valid_payload
):

    response = client.post(
        "/explain",
        json={
            **valid_payload,
            "top_n": 5
        }
    )

    assert response.status_code == 200

    assert len(
        response.json()["top_features"]
    ) == 5


def test_shap_invalid_top_n(
    client,
    valid_payload
):

    response = client.post(
        "/explain",
        json={
            **valid_payload,
            "top_n": 100
        }
    )

    assert response.status_code == 422


def test_shap_insufficient_data(
    client,
    valid_payload,
    dates
):

    for date in dates[10:]:

        valid_payload["readings"][date] = None

    response = client.post(
        "/explain",
        json=valid_payload
    )

    assert response.status_code == 422


# ========================================
# 7. Integration consistency
# ========================================

def test_single_bulk_consistency(
    client,
    valid_payload
):

    single_response = client.post(
        "/predict",
        json=valid_payload
    )

    data = pd.DataFrame(
        [valid_payload["readings"]]
    )

    data.insert(
        0,
        "consumer_id",
        valid_payload["consumer_id"]
    )

    bulk_response = upload_csv(
        client,
        data
    )

    assert single_response.status_code == 200

    assert bulk_response.status_code == 200

    single = single_response.json()

    bulk = bulk_response.json()["predictions"][0]

    assert single["risk_probability"] == pytest.approx(
        bulk["risk_probability"],
        abs=1e-10
    )

    assert single["prediction"] == bulk["prediction"]

    assert single["status"] == bulk["status"]


    # ========================================
# 8. Backend hardening tests
# ========================================

def test_validation_error_privacy(
    client,
    valid_payload,
    dates
):

    private_value = "PRIVATE_TEST_VALUE"

    valid_payload["readings"][dates[0]] = (
        private_value
    )

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422

    assert private_value not in response.text


def test_concurrency_limit(
    client,
    valid_payload
):

    from backend.services.concurrency import (
        inference_semaphore
    )

    from backend.config import (
        MAX_CONCURRENT_INFERENCE
    )

    acquired = 0

    try:

        for _ in range(MAX_CONCURRENT_INFERENCE):

            assert inference_semaphore.acquire(
                blocking=False
            )

            acquired += 1

        response = client.post(
            "/predict",
            json=valid_payload
        )

        assert response.status_code == 503

        assert response.headers["Retry-After"] == "5"

    finally:

        for _ in range(acquired):

            inference_semaphore.release()


def test_inference_slot_release():

    from backend.services.concurrency import (
        inference_slot,
        inference_semaphore
    )

    with pytest.raises(RuntimeError):

        with inference_slot():

            raise RuntimeError("Test failure")

    from backend.config import (
        MAX_CONCURRENT_INFERENCE
    )

    acquired = 0

    try:

        for _ in range(MAX_CONCURRENT_INFERENCE):

            assert inference_semaphore.acquire(
                blocking=False
            )

            acquired += 1

    finally:

        for _ in range(acquired):

            inference_semaphore.release()


def test_bulk_duplicate_columns(
    client,
    bulk_dataframe,
    dates
):

    bulk_dataframe.insert(
        len(bulk_dataframe.columns),
        dates[0],
        10.0,
        allow_duplicates=True
    )

    response = upload_csv(
        client,
        bulk_dataframe
    )

    assert response.status_code == 422


def test_bulk_non_numeric_reading(
    client,
    bulk_dataframe,
    dates
):

    bulk_dataframe[dates[0]] = (
        bulk_dataframe[dates[0]].astype(object)
    )

    bulk_dataframe.loc[
        0, dates[0]
    ] = "invalid"

    response = upload_csv(
        client,
        bulk_dataframe
    )

    assert response.status_code == 422
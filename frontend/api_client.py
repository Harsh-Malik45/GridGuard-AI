import requests

from config import (
    API_BASE_URL,
    ENDPOINTS,
    HEALTH_TIMEOUT,
    DEFAULT_TIMEOUT,
    PREDICTION_TIMEOUT,
    BULK_TIMEOUT,
    EXPLANATION_TIMEOUT
)


# ----------------------------------------
# Custom API exception
# ----------------------------------------

class APIError(Exception):

    def __init__(self, message, status_code=None):

        super().__init__(message)

        self.status_code = status_code


# ----------------------------------------
# Central API request handler
# ----------------------------------------

def api_request(
    method,
    endpoint,
    timeout=DEFAULT_TIMEOUT,
    **kwargs
):

    url = f"{API_BASE_URL}{endpoint}"

    try:

        response = requests.request(
            method=method,
            url=url,
            timeout=timeout,
            **kwargs
        )

    except requests.exceptions.Timeout:

        raise APIError(
            "The backend request timed out."
        )

    except requests.exceptions.ConnectionError:

        raise APIError(
            "Unable to connect to the backend. "
            "Please ensure FastAPI is running."
        )

    except requests.exceptions.RequestException:

        raise APIError(
            "Unable to complete the API request."
        )

    # Handle unsuccessful responses
    if not response.ok:

        messages = {
            400: "Invalid request.",
            401: "Authentication required.",
            403: "Access denied.",
            404: "API endpoint not found.",
            413: "Uploaded file is too large.",
            415: "Unsupported file type.",
            422: "Invalid input. Check the consumption data.",
            429: "Too many requests.",
            500: "An internal backend error occurred.",
            503: "Backend unavailable or busy. Try again shortly."
        }

        raise APIError(
            messages.get(
                response.status_code,
                "An unexpected API error occurred."
            ),
            status_code=response.status_code
        )

    try:

        return response.json()

    except ValueError:

        raise APIError(
            "The backend returned an invalid response."
        )


# ----------------------------------------
# Backend health
# ----------------------------------------

def check_health():

    try:

        return api_request(
            method="GET",
            endpoint=ENDPOINTS["health"],
            timeout=HEALTH_TIMEOUT
        )

    except APIError:

        return {
            "status": "unavailable",
            "model_loaded": False
        }


# ----------------------------------------
# Model information
# ----------------------------------------

def fetch_model_info():

    return api_request(
        method="GET",
        endpoint=ENDPOINTS["model_info"]
    )


# ----------------------------------------
# Input schema
# ----------------------------------------

def fetch_schema():

    return api_request(
        method="GET",
        endpoint=ENDPOINTS["schema"]
    )


# ----------------------------------------
# Single prediction
# ----------------------------------------

def predict_single(consumer_id, readings):

    payload = {
        "consumer_id": consumer_id,
        "readings": readings
    }

    return api_request(
        method="POST",
        endpoint=ENDPOINTS["predict"],
        timeout=PREDICTION_TIMEOUT,
        json=payload
    )


# ----------------------------------------
# Bulk prediction
# ----------------------------------------

def predict_bulk(file_name, file_content):

    files = {
        "file": (
            file_name,
            file_content,
            "text/csv"
        )
    }

    return api_request(
        method="POST",
        endpoint=ENDPOINTS["predict_bulk"],
        timeout=BULK_TIMEOUT,
        files=files
    )


# ----------------------------------------
# SHAP explanation
# ----------------------------------------

def explain_consumer(
    consumer_id,
    readings,
    top_n=10
):

    payload = {
        "consumer_id": consumer_id,
        "readings": readings,
        "top_n": top_n
    }

    return api_request(
        method="POST",
        endpoint=ENDPOINTS["explain"],
        timeout=EXPLANATION_TIMEOUT,
        json=payload
    )


# ----------------------------------------
# Model performance
# ----------------------------------------

def fetch_model_performance():

    return api_request(
        method="GET",
        endpoint=ENDPOINTS["model_performance"]
    )


# ----------------------------------------
# Feature importance
# ----------------------------------------

def fetch_feature_importance():

    return api_request(
        method="GET",
        endpoint=ENDPOINTS["feature_importance"]
    )


# ----------------------------------------
# Inference benchmarks
# ----------------------------------------

def fetch_benchmarks():

    return api_request(
        method="GET",
        endpoint=ENDPOINTS["benchmarks"]
    )
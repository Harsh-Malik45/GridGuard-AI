import json
import platform
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

from backend.main import app

from backend.config import (
    APP_NAME,
    APP_VERSION,
    MODEL_RUN_ID,
    FROZEN_THRESHOLD,
    REQUIRED_READINGS,
    MINIMUM_OBSERVED_READINGS,
    MAX_BULK_CONSUMERS,
    MAX_UPLOAD_SIZE_MB,
    MAX_CONCURRENT_INFERENCE
)


# ----------------------------------------
# Report paths
# ----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "phase10"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TEST_REPORT_PATH = (
    REPORT_DIR / "api_test_results.xml"
)


# ----------------------------------------
# Read actual automated test results
# ----------------------------------------

def read_test_results():

    tree = ET.parse(TEST_REPORT_PATH)

    root = tree.getroot()

    suites = (
        [root]
        if root.tag == "testsuite"
        else root.findall("testsuite")
    )

    total = sum(
        int(suite.get("tests", 0))
        for suite in suites
    )

    failures = sum(
        int(suite.get("failures", 0))
        for suite in suites
    )

    errors = sum(
        int(suite.get("errors", 0))
        for suite in suites
    )

    skipped = sum(
        int(suite.get("skipped", 0))
        for suite in suites
    )

    duration = sum(
        float(suite.get("time", 0))
        for suite in suites
    )

    passed = total - failures - errors - skipped

    return {
        "total_tests": total,
        "passed": passed,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "success_rate": (
            passed / total * 100
            if total else 0
        ),
        "execution_time_seconds": duration
    }


# ----------------------------------------
# Extract API endpoints
# ----------------------------------------

def get_api_endpoints():

    endpoints = []

    for route in app.routes:

        if not getattr(
            route,
            "include_in_schema",
            False
        ):
            continue

        for method in sorted(
            getattr(route, "methods", [])
        ):

            endpoints.append({
                "method": method,
                "path": route.path,
                "name": route.name
            })

    return endpoints


# ----------------------------------------
# Package versions
# ----------------------------------------

def get_package_versions():

    packages = [
        "fastapi",
        "uvicorn",
        "pydantic",
        "python-multipart",
        "httpx",
        "pytest",
        "anyio",
        "numpy",
        "pandas",
        "scikit-learn",
        "lightgbm",
        "shap",
        "joblib"
    ]

    return {
        package: version(package)
        for package in packages
    }


# ----------------------------------------
# Generate metadata
# ----------------------------------------

def generate_metadata():

    tests = read_test_results()

    endpoints = get_api_endpoints()

    metadata = {
        "project": APP_NAME,
        "phase": 10,
        "phase_name": "FastAPI Backend Development",
        "application_version": APP_VERSION,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "environment": {
            "python_version": platform.python_version(),
            "operating_system": platform.system()
        },

        "model": {
            "run_id": MODEL_RUN_ID,
            "classifier": "LightGBM",
            "calibration": "sigmoid",
            "decision_threshold": FROZEN_THRESHOLD,
            "engineered_features": 123,
            "processed_features": 140,
            "model_retrained": False
        },

        "api": {
            "framework": "FastAPI",
            "total_endpoints": len(endpoints),
            "endpoints": endpoints,
            "swagger_documentation": "/docs",
            "redoc_documentation": "/redoc"
        },

        "input_configuration": {
            "required_readings": REQUIRED_READINGS,
            "minimum_observed_readings": (
                MINIMUM_OBSERVED_READINGS
            ),
            "maximum_bulk_consumers": (
                MAX_BULK_CONSUMERS
            ),
            "maximum_upload_size_mb": (
                MAX_UPLOAD_SIZE_MB
            ),
            "maximum_concurrent_inference": (
                MAX_CONCURRENT_INFERENCE
            )
        },

        "testing": tests,

        "hardening": {
            "request_validation": True,
            "error_response_privacy": True,
            "concurrency_protection": True,
            "csv_schema_validation": True,
            "upload_file_size_limit": True,
            "insufficient_data_handling": True
        },

        "deployment_limitations": [
            "Authentication pending",
            "Rate limiting pending",
            "Server-level request limits pending",
            "Concurrent load testing pending",
            "Clean environment verification pending",
            "Real-world validation pending"
        ],

        "dependencies": get_package_versions()
    }

    output_path = (
        REPORT_DIR / "backend_metadata.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("Backend metadata generated successfully!")

    print("Total endpoints:", len(endpoints))

    print("Total tests:", tests["total_tests"])

    print("Passed tests:", tests["passed"])

    print("Success rate:", tests["success_rate"])

    print("Saved to:", output_path)


if __name__ == "__main__":

    generate_metadata()
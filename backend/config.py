from pathlib import Path

from src.inference.config import (
    FINAL_RUN_ID,
    INFERENCE_BUNDLE_PATH,
    MODEL_METADATA_PATH,
    EXPECTED_READINGS,
    FROZEN_THRESHOLD,
    MODEL_DISCLAIMER
)

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "GridGuard AI"
APP_VERSION = "1.0.0"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data"

MODEL_RUN_ID = FINAL_RUN_ID
MODEL_DIR = INFERENCE_BUNDLE_PATH.parent

# Report directories
PHASE7_DIR = REPORTS_DIR / "phase7"
PHASE8_DIR = REPORTS_DIR / "phase8"
PHASE9_DIR = REPORTS_DIR / "phase9"

# Evaluation artifacts
FINAL_METRICS_PATH = (
    PHASE7_DIR / "metrics" / "final_test_metrics.json"
)

CALIBRATION_SUMMARY_PATH = (
    PHASE7_DIR / "metrics" / "calibration_summary.json"
)

OPERATIONAL_ANALYSIS_PATH = (
    PHASE7_DIR / "metrics" / "operational_analysis.json"
)

GLOBAL_SHAP_PATH = (
    PHASE8_DIR / "metrics" / "global_shap_importance.csv"
)

GROUP_SHAP_PATH = (
    PHASE8_DIR / "metrics" / "group_shap_importance.csv"
)

PRODUCTION_METADATA_PATH = (
    PHASE9_DIR / "production_metadata.json"
)

BENCHMARK_SUMMARY_PATH = (
    PHASE9_DIR / "benchmark_summary.json"
)

# Input configuration
REQUIRED_READINGS = EXPECTED_READINGS
MINIMUM_OBSERVED_READINGS = 30

# API limits
MAX_BULK_CONSUMERS = 1000
MAX_UPLOAD_SIZE_MB = 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

DEFAULT_TOP_FEATURES = 10
MAX_TOP_FEATURES = 30

PREDICTION_DISCLAIMER = MODEL_DISCLAIMER

# Maximum simultaneous inference operations
MAX_CONCURRENT_INFERENCE = 2
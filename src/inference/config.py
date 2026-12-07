from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"

# Frozen model configuration
FINAL_RUN_ID = "f1c0a0465ba049febd4f"

FINAL_MODEL_DIR = (
    MODELS_DIR
    / "phase6"
    / "full"
    / FINAL_RUN_ID
)

INFERENCE_BUNDLE_PATH = (
    FINAL_MODEL_DIR / "inference.joblib"
)

MODEL_METADATA_PATH = (
    FINAL_MODEL_DIR / "metadata.json"
)

# Expected model configuration
MODEL_NAME = "LightGBM"

CALIBRATION_METHOD = "sigmoid"

EXPECTED_READINGS = 1034

EXPECTED_ENGINEERED_FEATURES = 123

EXPECTED_PROCESSED_FEATURES = 140

FROZEN_THRESHOLD = 0.11745158337609676

# Production configuration
DEFAULT_BATCH_SIZE = 1000

DEFAULT_TOP_FEATURES = 10

# Prediction labels
FLAGGED_LABEL = "Flagged for Inspection"

NORMAL_LABEL = "Not Flagged"

MODEL_DISCLAIMER = (
    "Predictions indicate estimated risk and "
    "require human verification. A flagged "
    "consumer is not confirmed to have "
    "committed electricity theft."
)
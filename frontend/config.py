import os

from pathlib import Path


# ----------------------------------------
# Application configuration
# ----------------------------------------

APP_NAME = "GridGuard AI"

APP_VERSION = "1.0.0"

APP_TAGLINE = (
    "Intelligent Electricity Risk Screening"
)


# ----------------------------------------
# Project paths
# ----------------------------------------

FRONTEND_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = FRONTEND_DIR.parent

ASSETS_DIR = FRONTEND_DIR / "assets"

CSS_PATH = ASSETS_DIR / "style.css"


# ----------------------------------------
# Backend configuration
# ----------------------------------------

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

HEALTH_TIMEOUT = 5

DEFAULT_TIMEOUT = 30

PREDICTION_TIMEOUT = 120

BULK_TIMEOUT = 180

EXPLANATION_TIMEOUT = 120


# ----------------------------------------
# API endpoints
# ----------------------------------------

ENDPOINTS = {

    "health": "/health",

    "model_info": "/model-info",

    "schema": "/schema",

    "predict": "/predict",

    "predict_bulk": "/predict-bulk",

    "explain": "/explain",

    "model_performance": "/model-performance",

    "feature_importance": "/feature-importance",

    "benchmarks": "/benchmarks"
}


# ----------------------------------------
# Theme colors
# ----------------------------------------

COLORS = {

    "primary": "#38BDF8",

    "secondary": "#6366F1",

    "background": "#0B1220",

    "surface": "#111C2E",

    "card": "#172338",

    "text": "#F1F5F9",

    "muted": "#94A3B8",

    "success": "#34D399",

    "warning": "#F59E0B",

    "danger": "#EF4444",

    "border": "#26364C"
}


# ----------------------------------------
# Prediction status colors
# ----------------------------------------

STATUS_COLORS = {

    "Not Flagged": COLORS["success"],

    "Flagged for Inspection": COLORS["warning"],

    "Insufficient Data": COLORS["muted"]
}


# ----------------------------------------
# Application disclaimer
# ----------------------------------------

DISCLAIMER = (
    "Predictions indicate estimated risk and "
    "require human verification. A flagged "
    "consumer is not confirmed to have "
    "committed electricity theft."
)
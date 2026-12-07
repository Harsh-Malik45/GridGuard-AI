from functools import lru_cache

import numpy as np
import pandas as pd
import shap

from src.feature_engineering import (
    extract_features_in_batches
)


@lru_cache(maxsize=1)
def get_shap_explainer(classifier):
    """
    Create and cache the SHAP TreeExplainer.
    """

    return shap.TreeExplainer(
        classifier,
        model_output="raw",
        feature_perturbation="tree_path_dependent"
    )


def prepare_explanation_features(
    bundle,
    raw,
    mask,
    indicators
):
    """
    Apply the frozen preprocessing pipeline.
    """

    if raw.empty:
        raise ValueError("Empty explanation input.")

    if not raw.index.equals(mask.index):
        raise ValueError("Missing mask index mismatch.")

    if not raw.columns.equals(mask.columns):
        raise ValueError("Missing mask column mismatch.")

    if not raw.index.equals(indicators.index):
        raise ValueError("Indicator index mismatch.")

    if not raw.notna().sum(axis=1).ge(30).all():
        raise ValueError(
            "Insufficient data for explanation."
        )

    # Frozen imputation
    imputed = bundle["imputer"].transform(raw)

    # Feature engineering
    features = extract_features_in_batches(
        imputed,
        mask,
        indicators,
        verbose=False
    )

    if features.columns.tolist() != list(
        bundle["feature_columns"]
    ):
        raise ValueError(
            "Engineered feature schema mismatch."
        )

    # Frozen feature preprocessing
    processed = bundle["preprocessor"].transform(
        features
    )

    if hasattr(processed, "toarray"):
        processed = processed.toarray()

    X = pd.DataFrame(
        np.asarray(processed),
        index=features.index,
        columns=bundle["processed_columns"]
    )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Invalid processed feature values."
        )

    return X


def explain_consumer(
    bundle,
    raw,
    mask,
    indicators,
    top_n=10
):
    """
    Generate SHAP explanations for one consumer.

    SHAP contributions explain the raw model score,
    not the calibrated probability directly.
    """

    if len(raw) != 1:
        raise ValueError(
            "Exactly one consumer is required."
        )

    X = prepare_explanation_features(
        bundle,
        raw,
        mask,
        indicators
    )

    classifier = bundle["classifier"]

    explainer = get_shap_explainer(classifier)

    explanation = explainer(X)

    values = np.asarray(
        explanation.values[0]
    )

    base_value = float(
        np.asarray(
            explanation.base_values
        ).reshape(-1)[0]
    )

    raw_score = float(
        classifier.predict(
            X,
            raw_score=True
        )[0]
    )

    reconstructed_score = (
        base_value + values.sum()
    )

    if not np.isfinite(values).all():
        raise ValueError("Invalid SHAP values.")

    if not np.isclose(
        raw_score,
        reconstructed_score,
        rtol=1e-6,
        atol=1e-6
    ):
        raise RuntimeError(
            "SHAP additivity verification failed."
        )

    contributions = pd.DataFrame({
        "feature": X.columns,
        "feature_value": X.iloc[0].to_numpy(),
        "shap_value": values,
        "absolute_shap": np.abs(values)
    })

    contributions["impact"] = np.select(
        [
            contributions["shap_value"] > 0,
            contributions["shap_value"] < 0
        ],
        [
            "Increases model score",
            "Decreases model score"
        ],
        default="No contribution"
    )

    contributions = (
        contributions
        .sort_values(
            "absolute_shap",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return {
        "base_value": base_value,
        "raw_model_score": raw_score,
        "reconstructed_score": float(
            reconstructed_score
        ),
        "additivity_error": float(
            abs(raw_score - reconstructed_score)
        ),
        "total_features": X.shape[1],
        "top_features": (
            contributions.head(top_n)
            .to_dict(orient="records")
        ),
        "explanation_space": "raw_model_score",
        "disclaimer": (
            "Feature contributions explain model "
            "behavior and do not establish "
            "electricity theft."
        )
    }
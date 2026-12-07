import streamlit as st

from components.charts import risk_gauge

# ----------------------------------------
# Data quality cards
# ----------------------------------------

def render_quality_cards(quality):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Readings",
        f"{quality['total_readings']:,}"
    )

    col2.metric(
        "Available Readings",
        f"{quality['available_readings']:,}"
    )

    col3.metric(
        "Missing Readings",
        f"{quality['missing_readings']:,}"
    )

    col4.metric(
        "Missing Percentage",
        f"{quality['missing_percentage']:.2f}%"
    )

# ----------------------------------------
# Prediction result
# ----------------------------------------

def render_prediction_result(result):

    st.subheader("Prediction Results")

    status = result["status"]

    probability = result["risk_probability"]

    threshold = result["decision_threshold"]

    if status == "Insufficient Data":

        st.warning(
            "Insufficient Data — the model "
            "cannot provide a reliable prediction."
        )

    elif status == "Flagged for Inspection":

        st.warning(
            "Flagged for Inspection — "
            "human review is recommended."
        )

    else:

        st.success(
            "Not Flagged — the estimated risk "
            "is below the decision threshold."
        )

    left, right = st.columns(2)

    with left:

        if probability is not None:

            st.plotly_chart(
                risk_gauge(
                    probability,
                    threshold
                ),
                use_container_width=True
            )

        else:

            st.info(
                "Risk probability unavailable."
            )

    with right:

        st.metric(
            "Estimated Risk",
            f"{probability:.2%}"
            if probability is not None
            else "N/A"
        )

        st.metric(
            "Decision Threshold",
            f"{threshold:.2%}"
        )

        st.metric(
            "Available Readings",
            result["available_readings"]
        )

        st.metric(
            "Missing Readings",
            result["missing_readings"]
        )

    st.caption(
        result.get(
            "disclaimer",
            "Predictions require human verification."
        )
    )



    # ----------------------------------------
# Bulk prediction summary
# ----------------------------------------

def render_bulk_summary(summary):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Consumers",
        f"{summary['total_consumers']:,}"
    )

    col2.metric(
        "Flagged for Inspection",
        f"{summary['flagged_consumers']:,}"
    )

    col3.metric(
        "Not Flagged",
        f"{summary['not_flagged_consumers']:,}"
    )

    col4.metric(
        "Insufficient Data",
        f"{summary['insufficient_data_consumers']:,}"
    )

    total = summary["total_consumers"]

    if total:

        flagged_rate = (
            summary["flagged_consumers"]
            / total * 100
        )

        st.caption(
            f"Flagged consumer rate: "
            f"{flagged_rate:.2f}%"
        )


        # ----------------------------------------
# SHAP explanation summary
# ----------------------------------------

def render_explanation_summary(
    base_value,
    raw_model_score,
    reconstructed_score,
    total_features
):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Base Model Score",
        f"{base_value:.4f}"
    )

    col2.metric(
        "Raw Model Score",
        f"{raw_model_score:.4f}"
    )

    col3.metric(
        "Reconstructed Score",
        f"{reconstructed_score:.4f}"
    )

    col4.metric(
        "Processed Features",
        total_features
    )

    error = abs(
        raw_model_score
        - reconstructed_score
    )

    if error < 1e-6:

        st.success(
            "SHAP additivity verified successfully."
        )

    else:

        st.warning(
            "SHAP reconstruction difference detected."
        )

    st.caption(
        f"Reconstruction error: {error:.3e}"
    )

    # ----------------------------------------
# Model performance cards
# ----------------------------------------

def render_performance_cards(metrics):

    metric_groups = [

        [
            ("Accuracy", "accuracy"),
            ("ROC-AUC", "roc_auc"),
            ("Precision", "precision"),
            ("Recall", "recall")
        ],

        [
            ("F1 Score", "f1"),
            ("F2 Score", "f2"),
            ("Balanced Accuracy", "balanced_accuracy"),
            ("Average Precision", "average_precision")
        ]
    ]

    for group in metric_groups:

        columns = st.columns(4)

        for column, (label, key) in zip(
            columns,
            group
        ):

            value = metrics.get(key)

            column.metric(
                label,
                f"{float(value):.2%}"
                if value is not None
                else "N/A"
            )


# ----------------------------------------
# Confusion matrix summary
# ----------------------------------------

def render_confusion_summary(tn, fp, fn, tp):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "True Negatives",
        f"{tn:,}"
    )

    col2.metric(
        "False Positives",
        f"{fp:,}"
    )

    col3.metric(
        "False Negatives",
        f"{fn:,}"
    )

    col4.metric(
        "True Positives",
        f"{tp:,}"
    )

    # ----------------------------------------
# Global feature importance summary
# ----------------------------------------

def render_feature_importance_summary(
    global_data,
    group_data
):

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Processed Features",
        f"{global_data['feature'].nunique():,}"
    )

    col2.metric(
        "Explanation Method",
        "SHAP"
    )

    col3.metric(
        "Classification Groups",
        group_data["group"].nunique()
        if "group" in group_data.columns
        else 0
    )

    if not global_data.empty:

        strongest = global_data.loc[
            global_data["mean_abs_shap"].idxmax()
        ]

        feature_name = (
            str(strongest["feature"])
            .replace("_", " ")
            .title()
        )

        st.caption(
            f"Most influential feature: "
            f"{feature_name} | "
            f"Mean absolute SHAP: "
            f"{strongest['mean_abs_shap']:.4f}"
        )

        # ========================================
# SYSTEM HEALTH CARDS
# ========================================


def render_system_health_cards(
    health,
    response_ms=None
):

    healthy = (
        health.get("status") == "healthy"
    )

    model_loaded = bool(
        health.get("model_loaded", False)
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Backend Status",
        "Healthy" if healthy else "Unavailable"
    )

    col2.metric(
        "Model Status",
        "Loaded" if model_loaded else "Not Ready"
    )

    col3.metric(
        "API Response Time",
        f"{response_ms:.2f} ms"
        if response_ms is not None
        else "N/A"
    )

    col4.metric(
        "API Version",
        health.get("version", "N/A")
    )

    if healthy and model_loaded:

        st.success(
            "Backend is healthy and the "
            "machine learning model is ready."
        )

    else:

        st.warning(
            "Backend or model is currently "
            "unavailable."
        )


# ----------------------------------------
# Benchmark summary cards
# ----------------------------------------

def render_benchmark_summary(
    single_latency,
    shap_latency,
    peak_throughput,
    recommended_batch
):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Single Prediction",
        f"{single_latency:.3f} s"
        if single_latency is not None
        else "N/A"
    )

    col2.metric(
        "SHAP Explanation",
        f"{shap_latency:.3f} s"
        if shap_latency is not None
        else "N/A"
    )

    col3.metric(
        "Peak Bulk Throughput",
        f"{peak_throughput:.2f}/s"
        if peak_throughput is not None
        else "N/A"
    )

    col4.metric(
        "Recommended Batch Size",
        f"{recommended_batch:,}"
        if recommended_batch is not None
        else "N/A"
    )
import json

import pandas as pd
import streamlit as st

from api_client import (
    APIError,
    fetch_model_performance
)

from components.common import (
    page_header,
    show_api_error,
    show_backend_unavailable
)

from components.cards import (
    render_performance_cards,
    render_confusion_summary
)

from components.charts import (
    classification_metrics_chart,
    confusion_matrix_chart,
    actual_predicted_chart,
    calibration_comparison_chart,
    inspection_effectiveness_chart
)

from utils.data_utils import (
    export_prediction_csv
)


# ----------------------------------------
# Cache evaluation results
# ----------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def load_performance():

    return fetch_model_performance()


# ----------------------------------------
# Retrieve available metric
# ----------------------------------------

def get_value(data, *keys):

    for key in keys:

        value = data.get(key)

        if value is not None:

            return value

    return None


# ----------------------------------------
# Normalize metric names
# ----------------------------------------

def normalize_metrics(metrics):

    normalized = metrics.copy()

    aliases = {

        "f1": ["f1_score"],

        "f2": ["f2_score"],

        "roc_auc": ["roc_auc_score"],

        "average_precision": [
            "pr_auc",
            "average_precision_score"
        ],

        "tn": ["true_negatives", "true_negative"],

        "fp": ["false_positives", "false_positive"],

        "fn": ["false_negatives", "false_negative"],

        "tp": ["true_positives", "true_positive"]
    }

    for target, alternatives in aliases.items():

        if normalized.get(target) is None:

            normalized[target] = get_value(
                metrics,
                *alternatives
            )

    return normalized


# ----------------------------------------
# Extract confusion matrix
# ----------------------------------------

def extract_confusion_matrix(metrics):

    values = [
        metrics.get("tn"),
        metrics.get("fp"),
        metrics.get("fn"),
        metrics.get("tp")
    ]

    if all(value is not None for value in values):

        return tuple(
            int(value)
            for value in values
        )

    matrix = metrics.get("confusion_matrix")

    if (
        isinstance(matrix, list)
        and len(matrix) == 2
        and all(
            isinstance(row, list) and len(row) == 2
            for row in matrix
        )
    ):

        return (
            int(matrix[0][0]),
            int(matrix[0][1]),
            int(matrix[1][0]),
            int(matrix[1][1])
        )

    return None


# ----------------------------------------
# Classification tab
# ----------------------------------------

def render_classification(metrics):

    st.subheader("Classification Metrics")

    render_performance_cards(metrics)

    st.plotly_chart(
        classification_metrics_chart(metrics),
        use_container_width=True
    )

    st.subheader("Additional Evaluation Metrics")

    extra_metrics = {

        "Specificity": metrics.get(
            "specificity"
        ),

        "Matthews Correlation Coefficient":
            get_value(metrics, "mcc",
                      "matthews_corrcoef"),

        "Brier Score": metrics.get(
            "brier_score"
        ),

        "Log Loss": metrics.get(
            "log_loss"
        )
    }

    rows = [

        {
            "Metric": name,
            "Value": round(float(value), 6)
        }

        for name, value in extra_metrics.items()

        if value is not None
    ]

    if rows:

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True
        )

    st.subheader("Understanding Model Performance")

    with st.expander("Accuracy"):

        st.write(
            "The proportion of correctly classified "
            "consumers. Accuracy alone can be misleading "
            "when positive labels are relatively rare."
        )

    with st.expander("Precision"):

        st.write(
            "The proportion of flagged consumers "
            "that have positive dataset labels."
        )

    with st.expander("Recall"):

        st.write(
            "The proportion of positive dataset labels "
            "successfully identified by the model."
        )

    with st.expander("ROC-AUC and Average Precision"):

        st.write(
            "ROC-AUC measures ranking discrimination. "
            "Average precision summarizes precision-recall "
            "performance across decision thresholds."
        )

    with st.expander("F1 and F2 Scores"):

        st.write(
            "F1 balances precision and recall. "
            "F2 places greater emphasis on recall."
        )


# ----------------------------------------
# Confusion matrix tab
# ----------------------------------------

def render_confusion(metrics):

    st.subheader("Confusion Matrix Analysis")

    confusion = extract_confusion_matrix(
        metrics
    )

    if confusion is None:

        st.warning(
            "Confusion matrix fields were not found "
            "in the API response."
        )

        return

    tn, fp, fn, tp = confusion

    render_confusion_summary(
        tn, fp, fn, tp
    )

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            confusion_matrix_chart(
                tn, fp, fn, tp
            ),
            use_container_width=True
        )

    with right:

        st.plotly_chart(
            actual_predicted_chart(
                tn, fp, fn, tp
            ),
            use_container_width=True
        )

    st.subheader("Classification Interpretation")

    st.success(
        f"{tn:,} normal-labelled consumers were "
        "correctly not flagged."
    )

    st.success(
        f"{tp:,} positive-labelled consumers were "
        "successfully flagged."
    )

    st.warning(
        f"{fp:,} normal-labelled consumers were "
        "flagged for inspection."
    )

    st.warning(
        f"{fn:,} positive-labelled consumers were "
        "not identified by the model."
    )

    total = tn + fp + fn + tp

    if total:

        majority_baseline = max(
            tn + fp,
            fn + tp
        ) / total

        st.metric(
            "Majority-Class Accuracy Baseline",
            f"{majority_baseline:.2%}"
        )

        st.info(
            "The model prioritizes identifying "
            "positive-labelled consumers rather than "
            "maximizing accuracy alone."
        )


# ----------------------------------------
# Calibration tab
# ----------------------------------------

def render_calibration(calibration):

    st.subheader("Probability Calibration")

    st.write(
        "Calibration improves the relationship "
        "between predicted probabilities and "
        "observed outcome frequencies."
    )

    comparisons = [

        (
            "Brier Score",
            ["raw_brier", "raw_brier_score"],
            ["calibrated_brier",
             "calibrated_brier_score"]
        ),

        (
            "Log Loss",
            ["raw_log_loss"],
            ["calibrated_log_loss"]
        ),

        (
            "Expected Calibration Error",
            ["raw_ece"],
            ["calibrated_ece"]
        )
    ]

    found = False

    for name, raw_keys, calibrated_keys in comparisons:

        raw = get_value(
            calibration,
            *raw_keys
        )

        calibrated = get_value(
            calibration,
            *calibrated_keys
        )

        if raw is None or calibrated is None:

            continue

        found = True

        raw = float(raw)

        calibrated = float(calibrated)

        improvement = (
            (raw - calibrated) / raw * 100
            if raw > 0
            else None
        )

        left, right = st.columns([2, 1])

        with left:

            st.plotly_chart(
                calibration_comparison_chart(
                    name,
                    raw,
                    calibrated
                ),
                use_container_width=True
            )

        with right:

            st.metric(
                f"Raw {name}",
                f"{raw:.6f}"
            )

            st.metric(
                f"Calibrated {name}",
                f"{calibrated:.6f}"
            )

            if improvement is not None:

                st.metric(
                    "Relative Reduction",
                    f"{improvement:.2f}%"
                )

    if not found:

        st.info(
            "Calibration results are available "
            "below. Chart field mapping requires "
            "verification against the API response."
        )

    with st.expander("Complete Calibration Results"):

        st.json(calibration)

    st.caption(
        "Lower Brier score, log loss and calibration "
        "error generally indicate better performance "
        "on these probability-quality measures."
    )


# ----------------------------------------
# Operational analysis tab
# ----------------------------------------

def render_operational(metrics, operational):

    st.subheader("Operational Performance")

    confusion = extract_confusion_matrix(
        metrics
    )

    if confusion is None:

        st.warning(
            "Operational analysis requires "
            "confusion matrix counts."
        )

        return

    tn, fp, fn, tp = confusion

    total = tn + fp + fn + tp

    flagged = tp + fp

    actual_positive = tp + fn

    if total == 0:

        return

    prevalence = actual_positive / total

    random_expected = flagged * prevalence

    lift = (
        tp / random_expected
        if random_expected > 0
        else None
    )

    inspections_per_positive = (
        flagged / tp
        if tp > 0
        else None
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Flagged Consumers",
        f"{flagged:,}"
    )

    col2.metric(
        "Flagged Rate",
        f"{flagged / total:.2%}"
    )

    col3.metric(
        "Inspection Lift",
        f"{lift:.2f}x"
        if lift is not None
        else "N/A"
    )

    col4.metric(
        "Inspections per Positive",
        f"{inspections_per_positive:.2f}"
        if inspections_per_positive is not None
        else "N/A"
    )

    st.plotly_chart(
        inspection_effectiveness_chart(
            model_detected=tp,
            random_expected=random_expected
        ),
        use_container_width=True
    )

    st.subheader("Inspection Budget Comparison")

    comparison = pd.DataFrame([

        {
            "Strategy": "GridGuard AI",
            "Inspection Budget": flagged,
            "Positive Labels Captured": tp
        },

        {
            "Strategy": "Random Selection",
            "Inspection Budget": flagged,
            "Positive Labels Captured":
                round(random_expected, 2)
        }
    ])

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    if lift is not None:

        st.info(
            f"At the same inspection budget, "
            f"the model captured {lift:.2f} times "
            "as many positive dataset labels as "
            "expected from random selection."
        )

    with st.expander("Complete Operational Results"):

        st.json(operational)

    st.warning(
        "This comparison is based on historical "
        "held-out dataset labels. It does not "
        "guarantee real-world inspection outcomes."
    )


# ----------------------------------------
# Evaluation reports tab
# ----------------------------------------

def render_reports(performance, metrics):

    st.subheader("Evaluation Reports")

    rows = [

        {
            "metric": key,
            "value": value
        }

        for key, value in metrics.items()

        if isinstance(
            value,
            (int, float, str)
        )
    ]

    report = pd.DataFrame(rows)

    st.dataframe(
        report,
        hide_index=True,
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        st.download_button(
            "Download Evaluation Metrics",
            data=export_prediction_csv(report),
            file_name="model_evaluation_metrics.csv",
            mime="text/csv",
            use_container_width=True
        )

    with right:

        st.download_button(
            "Download Complete Evaluation",
            data=json.dumps(
                performance,
                indent=4
            ),
            file_name="model_evaluation_report.json",
            mime="application/json",
            use_container_width=True
        )

    with st.expander("Raw Evaluation API Response"):

        st.json(performance)


# ----------------------------------------
# Main performance dashboard
# ----------------------------------------

def render(is_healthy):

    page_header(
        "Model Performance",
        "Explore held-out classification metrics, "
        "calibration quality and operational effectiveness."
    )

    if not is_healthy:

        show_backend_unavailable()

        return

    try:

        with st.spinner(
            "Loading evaluation results..."
        ):

            performance = load_performance()

    except APIError as error:

        show_api_error(error)

        return

    metrics = normalize_metrics(
        performance.get("metrics", {})
    )

    calibration = performance.get(
        "calibration",
        performance.get(
            "calibration_summary",
            {}
        )
    )

    operational = performance.get(
        "operational",
        performance.get(
            "operational_analysis",
            {}
        )
    )

    if not metrics:

        st.error(
            "Evaluation metrics are unavailable."
        )

        return

    # ------------------------------------
    # Evaluation overview
    # ------------------------------------

    col1, col2, col3 = st.columns(3)

    consumers = metrics.get(
        "test_consumers"
    )

    threshold = get_value(
        metrics,
        "decision_threshold",
        "threshold"
    )

    col1.metric(
        "Held-out Consumers",
        f"{int(consumers):,}"
        if consumers is not None
        else "N/A"
    )

    col2.metric(
        "Decision Threshold",
        f"{float(threshold):.2%}"
        if threshold is not None
        else "N/A"
    )

    col3.metric(
        "Evaluation Type",
        "Held-out Test"
    )

    st.caption(
        "These results describe the frozen model's "
        "historical held-out evaluation."
    )

    st.divider()

    # ------------------------------------
    # Dashboard tabs
    # ------------------------------------

    tabs = st.tabs([

        "Classification",

        "Confusion Matrix",

        "Calibration",

        "Operational Analysis",

        "Evaluation Reports"
    ])

    with tabs[0]:

        render_classification(metrics)

    with tabs[1]:

        render_confusion(metrics)

    with tabs[2]:

        render_calibration(calibration)

    with tabs[3]:

        render_operational(
            metrics,
            operational
        )

    with tabs[4]:

        render_reports(
            performance,
            metrics
        )

    st.divider()

    st.info(
        performance.get(
            "disclaimer",
            "Predictions indicate estimated risk "
            "and require human verification."
        )
    )
import json
import math
import time

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from api_client import (
    APIError,
    check_health,
    fetch_model_info,
    fetch_schema,
    fetch_benchmarks
)

from config import API_BASE_URL

from components.common import (
    page_header,
    show_api_error,
    show_backend_unavailable
)

from components.cards import (
    render_system_health_cards,
    render_benchmark_summary
)

from components.charts import (
    inference_latency_chart,
    bulk_throughput_chart,
    bulk_execution_time_chart,
    api_response_time_chart
)

from utils.data_utils import (
    export_prediction_csv
)


# ----------------------------------------
# Cache system information
# ----------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def load_system_information():

    return {
        "model": fetch_model_info(),
        "schema": fetch_schema(),
        "benchmarks": fetch_benchmarks()
    }


# ----------------------------------------
# Safe numeric conversion
# ----------------------------------------

def numeric_value(value):

    try:

        result = float(value)

        if math.isfinite(result):

            return result

    except (TypeError, ValueError):

        pass

    return None


# ----------------------------------------
# Find numeric values in nested JSON
# ----------------------------------------

def find_number(data, keys):

    if not isinstance(data, dict):

        return None

    for key in keys:

        if key in data:

            value = numeric_value(data[key])

            if value is not None:

                return value

    for value in data.values():

        if isinstance(value, dict):

            result = find_number(value, keys)

            if result is not None:

                return result

    return None


# ----------------------------------------
# Extract benchmark latency
# ----------------------------------------

def extract_latency(benchmarks, operation):

    direct_keys = {

        "single": [
            "single_prediction_mean_seconds",
            "single_prediction_mean_latency",
            "single_mean_latency_seconds",
            "single_prediction_latency_seconds"
        ],

        "shap": [
            "shap_mean_seconds",
            "shap_mean_latency_seconds",
            "shap_explanation_mean_seconds",
            "shap_latency_seconds"
        ]
    }

    result = find_number(
        benchmarks,
        direct_keys[operation]
    )

    if result is not None:

        return result

    section_names = {

        "single": [
            "single_prediction",
            "single_prediction_latency",
            "single_prediction_benchmark"
        ],

        "shap": [
            "shap",
            "shap_latency",
            "shap_explanation",
            "shap_latency_benchmark"
        ]
    }

    for section in section_names[operation]:

        value = benchmarks.get(section)

        if isinstance(value, dict):

            result = find_number(
                value,
                [
                    "mean_seconds",
                    "mean_latency_seconds",
                    "mean_latency",
                    "mean"
                ]
            )

            if result is not None:

                return result

    return None


# ----------------------------------------
# Extract bulk benchmark records
# ----------------------------------------

def extract_bulk_records(benchmarks):

    candidates = [

        "bulk_prediction",

        "bulk_benchmarks",

        "bulk_prediction_benchmark",

        "bulk_scalability",

        "bulk_results"
    ]

    records = None

    for key in candidates:

        value = benchmarks.get(key)

        if isinstance(value, list):

            records = value

            break

        if isinstance(value, dict):

            for nested_key in [
                "records",
                "results",
                "benchmarks"
            ]:

                nested = value.get(nested_key)

                if isinstance(nested, list):

                    records = nested

                    break

        if records is not None:

            break

    if not records:

        return pd.DataFrame()

    data = pd.DataFrame(records)

    aliases = {

        "batch_size": [
            "consumers",
            "n_consumers",
            "num_consumers"
        ],

        "execution_seconds": [
            "execution_time_seconds",
            "elapsed_seconds",
            "total_seconds",
            "latency_seconds"
        ],

        "throughput": [
            "consumers_per_second",
            "throughput_consumers_per_second",
            "throughput_per_second"
        ]
    }

    for target, alternatives in aliases.items():

        if target in data.columns:

            continue

        for alternative in alternatives:

            if alternative in data.columns:

                data = data.rename(
                    columns={
                        alternative: target
                    }
                )

                break

    required = {
        "batch_size",
        "execution_seconds",
        "throughput"
    }

    if not required.issubset(data.columns):

        return pd.DataFrame()

    for column in required:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=list(required)
    )

    data = data[
        (data["batch_size"] > 0)
        & (data["execution_seconds"] > 0)
        & (data["throughput"] >= 0)
    ].copy()

    return data


# ----------------------------------------
# Perform live health check
# ----------------------------------------

def perform_health_check():

    start = time.perf_counter()

    health = check_health()

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    healthy = (
        health.get("status") == "healthy"
        and health.get("model_loaded", False)
    )

    checked_at = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    result = {
        "health": health,
        "response_ms": elapsed_ms if healthy else None,
        "checked_at": checked_at
    }

    st.session_state[
        "system_health_result"
    ] = result

    if healthy:

        history = st.session_state.get(
            "system_health_history",
            []
        )

        check_number = st.session_state.get(
            "system_health_check_number",
            0
        ) + 1

        st.session_state[
            "system_health_check_number"
        ] = check_number

        history.append({
            "check": check_number,
            "checked_at": checked_at,
            "response_ms": elapsed_ms
        })

        st.session_state[
            "system_health_history"
        ] = history[-20:]

    return result


# ----------------------------------------
# Live health tab
# ----------------------------------------

def render_live_health(result):

    st.subheader("Live System Status")

    health = result["health"]

    response_ms = result["response_ms"]

    render_system_health_cards(
        health,
        response_ms
    )

    st.caption(
        f"Last checked: {result['checked_at']}"
    )

    st.subheader("Backend Connection")

    st.code(
        API_BASE_URL,
        language=None
    )

    st.write(
        "Health endpoint: /health"
    )

    history = st.session_state.get(
        "system_health_history",
        []
    )

    if history:

        data = pd.DataFrame(history)

        st.plotly_chart(
            api_response_time_chart(data),
            use_container_width=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Average Response",
            f"{data['response_ms'].mean():.2f} ms"
        )

        col2.metric(
            "Fastest Response",
            f"{data['response_ms'].min():.2f} ms"
        )

        col3.metric(
            "Slowest Response",
            f"{data['response_ms'].max():.2f} ms"
        )

        st.caption(
            "Based on up to 20 successful health "
            "checks in the current browser session."
        )

    with st.expander("Health API Response"):

        st.json(health)

    st.info(
        "Health response time measures the frontend "
        "request to the health endpoint. It is not "
        "the model prediction latency."
    )


# ----------------------------------------
# Benchmark tab
# ----------------------------------------

def render_benchmarks(benchmarks):

    st.subheader("Production Inference Benchmarks")

    single_latency = extract_latency(
        benchmarks,
        "single"
    )

    shap_latency = extract_latency(
        benchmarks,
        "shap"
    )

    peak_throughput = find_number(
        benchmarks,
        [
            "peak_bulk_throughput",
            "peak_throughput",
            "peak_throughput_consumers_per_second",
            "max_throughput"
        ]
    )

    recommended_batch = find_number(
        benchmarks,
        [
            "recommended_batch_size",
            "recommended_bulk_batch_size"
        ]
    )

    if recommended_batch is not None:

        recommended_batch = int(
            recommended_batch
        )

    bulk_data = extract_bulk_records(
        benchmarks
    )

    if (
        peak_throughput is None
        and not bulk_data.empty
    ):

        peak_throughput = float(
            bulk_data["throughput"].max()
        )

    render_benchmark_summary(
        single_latency,
        shap_latency,
        peak_throughput,
        recommended_batch
    )

    # ------------------------------------
    # Inference latency
    # ------------------------------------

    latency_records = []

    if single_latency is not None:

        latency_records.append({
            "operation": "Single Prediction",
            "latency_seconds": single_latency
        })

    if shap_latency is not None:

        latency_records.append({
            "operation": "SHAP Explanation",
            "latency_seconds": shap_latency
        })

    if latency_records:

        st.plotly_chart(
            inference_latency_chart(
                pd.DataFrame(latency_records)
            ),
            use_container_width=True
        )

    # ------------------------------------
    # Bulk scalability
    # ------------------------------------

    if not bulk_data.empty:

        left, right = st.columns(2)

        with left:

            st.plotly_chart(
                bulk_throughput_chart(
                    bulk_data
                ),
                use_container_width=True
            )

        with right:

            st.plotly_chart(
                bulk_execution_time_chart(
                    bulk_data
                ),
                use_container_width=True
            )

        st.subheader(
            "Detailed Bulk Benchmark Results"
        )

        st.dataframe(
            bulk_data[
                [
                    "batch_size",
                    "execution_seconds",
                    "throughput"
                ]
            ],
            hide_index=True,
            use_container_width=True,
            column_config={

                "batch_size":
                    "Batch Size",

                "execution_seconds":
                    st.column_config.NumberColumn(
                        "Execution Time (s)",
                        format="%.4f"
                    ),

                "throughput":
                    st.column_config.NumberColumn(
                        "Consumers per Second",
                        format="%.2f"
                    )
            }
        )

        st.download_button(
            "Download Bulk Benchmark CSV",
            data=export_prediction_csv(
                bulk_data
            ),
            file_name="bulk_benchmark_results.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Detailed bulk benchmark records "
            "were not found in the benchmark "
            "summary response."
        )

    st.warning(
        "These benchmarks were recorded during "
        "Phase 9 local inference testing. "
        "They are not live cloud performance "
        "measurements or guaranteed response times."
    )

    with st.expander("Complete Benchmark Response"):

        st.json(benchmarks)


# ----------------------------------------
# System configuration tab
# ----------------------------------------

def render_configuration(model, schema):

    st.subheader("Machine Learning Configuration")

    model_rows = [

        {
            "Configuration": key.replace(
                "_", " "
            ).title(),

            "Value": str(value)
        }

        for key, value in model.items()

        if isinstance(
            value,
            (str, int, float, bool)
        )

        and key != "disclaimer"
    ]

    st.dataframe(
        pd.DataFrame(model_rows),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Input Requirements and Limits")

    schema_rows = [

        {
            "Configuration": key.replace(
                "_", " "
            ).title(),

            "Value": str(value)
        }

        for key, value in schema.items()

        if isinstance(
            value,
            (str, int, float, bool)
        )
    ]

    st.dataframe(
        pd.DataFrame(schema_rows),
        hide_index=True,
        use_container_width=True
    )

    required_dates = schema.get(
        "required_dates",
        []
    )

    if required_dates:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Required Readings",
            f"{len(required_dates):,}"
        )

        col2.metric(
            "Start Date",
            required_dates[0]
        )

        col3.metric(
            "End Date",
            required_dates[-1]
        )

    st.subheader("Available API Endpoints")

    endpoints = pd.DataFrame([

        ["GET", "/health",
         "Backend and model status"],

        ["GET", "/model-info",
         "Model configuration"],

        ["GET", "/schema",
         "Input requirements"],

        ["POST", "/predict",
         "Single consumer prediction"],

        ["POST", "/predict-bulk",
         "Bulk consumer prediction"],

        ["POST", "/explain",
         "Individual SHAP explanation"],

        ["GET", "/model-performance",
         "Held-out evaluation results"],

        ["GET", "/feature-importance",
         "Global SHAP analysis"],

        ["GET", "/benchmarks",
         "Inference benchmark results"]

    ], columns=[
        "Method",
        "Endpoint",
        "Purpose"
    ])

    st.dataframe(
        endpoints,
        hide_index=True,
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        st.link_button(
            "Swagger API Documentation",
            f"{API_BASE_URL}/docs",
            use_container_width=True
        )

    with right:

        st.link_button(
            "ReDoc API Documentation",
            f"{API_BASE_URL}/redoc",
            use_container_width=True
        )


# ----------------------------------------
# System reports tab
# ----------------------------------------

def render_system_reports(
    health_result,
    information
):

    st.subheader("System Reports")

    report = {

        "health": health_result,

        "model_information":
            information["model"],

        "input_schema":
            information["schema"],

        "benchmarks":
            information["benchmarks"]
    }

    left, right = st.columns(2)

    with left:

        st.download_button(
            "Download Complete System Report",
            data=json.dumps(
                report,
                indent=4
            ),
            file_name="gridguard_system_report.json",
            mime="application/json",
            use_container_width=True
        )

    with right:

        st.download_button(
            "Download Benchmark Report",
            data=json.dumps(
                information["benchmarks"],
                indent=4
            ),
            file_name="inference_benchmarks.json",
            mime="application/json",
            use_container_width=True
        )

    history = st.session_state.get(
        "system_health_history",
        []
    )

    if history:

        st.download_button(
            "Download Health Check History",
            data=export_prediction_csv(
                pd.DataFrame(history)
            ),
            file_name="health_check_history.csv",
            mime="text/csv"
        )

    with st.expander("Complete System Information"):

        st.json(report)


# ----------------------------------------
# Main System Health page
# ----------------------------------------

def render(is_healthy):

    page_header(
        "System Health",
        "Monitor backend availability, model "
        "readiness and inference performance."
    )

    # Do not block this page using the
    # sidebar health status. Users must
    # be able to inspect an offline backend.

    refresh = st.button(
        "Refresh System Status",
        type="primary"
    )

    if refresh:

        load_system_information.clear()

    if (
        refresh
        or "system_health_result"
        not in st.session_state
    ):

        with st.spinner(
            "Checking backend health..."
        ):

            perform_health_check()

    result = st.session_state[
        "system_health_result"
    ]

    health = result["health"]

    healthy = (
        health.get("status") == "healthy"
        and health.get("model_loaded", False)
    )

    if not healthy:

        render_live_health(result)

        show_backend_unavailable()

        return

    try:

        information = load_system_information()

    except APIError as error:

        render_live_health(result)

        show_api_error(error)

        return

    tabs = st.tabs([

        "Live Health",

        "Inference Benchmarks",

        "System Configuration",

        "System Reports"
    ])

    with tabs[0]:

        render_live_health(result)

    with tabs[1]:

        render_benchmarks(
            information["benchmarks"]
        )

    with tabs[2]:

        render_configuration(
            information["model"],
            information["schema"]
        )

    with tabs[3]:

        render_system_reports(
            result,
            information
        )
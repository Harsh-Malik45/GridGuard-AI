import hashlib
import json

import pandas as pd
import streamlit as st

from api_client import (
    APIError,
    fetch_schema,
    predict_single,
    explain_consumer
)

from components.common import (
    page_header,
    show_api_error,
    show_backend_unavailable
)

from components.cards import (
    render_quality_cards,
    render_prediction_result,
    render_explanation_summary
)

from components.charts import (
    shap_contribution_chart,
    local_feature_importance_chart,
    shap_waterfall_chart
)

from utils.data_utils import (
    create_single_template,
    read_single_csv,
    calculate_data_quality,
    readings_to_payload,
    export_prediction_csv
)

from utils.formatters import (
    format_feature_name,
    shap_direction
)


# ----------------------------------------
# Fetch backend schema
# ----------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def load_schema():

    return fetch_schema()


# ----------------------------------------
# Render Explainable AI page
# ----------------------------------------

def render(is_healthy):

    page_header(
        "Explainable Artificial Intelligence",
        "Understand individual model predictions "
        "through SHAP feature contributions."
    )

    if not is_healthy:

        show_backend_unavailable()

        return

    try:

        schema = load_schema()

    except APIError as error:

        show_api_error(error)

        return

    required_dates = schema["required_dates"]

    minimum_observed = schema[
        "minimum_observed_readings"
    ]

    # ------------------------------------
    # SHAP introduction
    # ------------------------------------

    with st.expander("What is SHAP?"):

        st.write(
            "SHAP stands for SHapley Additive "
            "exPlanations. It estimates how individual "
            "features contribute to a model output."
        )

        st.markdown(
            """
            - Positive SHAP values increase the raw model score.
            - Negative SHAP values decrease the raw model score.
            - Larger absolute values indicate stronger contributions.
            - SHAP contributions do not establish causation or theft.
            """
        )

        st.latex(
            r"f(x)=\phi_0+\sum_{i=1}^{n}\phi_i"
        )

    st.download_button(
        "Download Consumer CSV Template",
        data=create_single_template(
            required_dates
        ),
        file_name="shap_consumer_template.csv",
        mime="text/csv"
    )

    st.divider()

    # ------------------------------------
    # Consumer input
    # ------------------------------------

    st.subheader("Consumer Information")

    consumer_id = st.text_input(
        "Consumer Identifier",
        value="DEMO_001",
        max_chars=100,
        key="shap_consumer_id"
    ).strip()

    uploaded_file = st.file_uploader(
        "Upload Electricity Consumption CSV",
        type=["csv"],
        key="shap_consumer_upload"
    )

    top_n = st.slider(
        "Number of Features to Explain",
        min_value=1,
        max_value=30,
        value=10,
        step=1
    )

    if uploaded_file is None:

        st.info(
            "Upload a consumer CSV to "
            "generate a SHAP explanation."
        )

        return

    if not consumer_id:

        st.error(
            "Consumer identifier is required."
        )

        return

    # ------------------------------------
    # Validate consumption readings
    # ------------------------------------

    try:

        readings = read_single_csv(
            uploaded_file.getvalue(),
            required_dates
        )

    except (ValueError, UnicodeError):

        st.error(
            "Invalid consumption CSV. "
            "Check the required dates and values."
        )

        return

    quality = calculate_data_quality(
        readings
    )

    st.subheader("Data Quality")

    render_quality_cards(quality)

    # ------------------------------------
    # Insufficient-data protection
    # ------------------------------------

    if (
        quality["available_readings"]
        < minimum_observed
    ):

        st.warning(
            f"At least {minimum_observed} observed "
            "readings are required to generate "
            "a model explanation."
        )

        return

    payload = readings_to_payload(
        readings
    )

    input_hash = hashlib.sha256(
        json.dumps(
            {
                "consumer_id": consumer_id,
                "readings": payload,
                "top_n": top_n
            },
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()

    st.divider()

    # ------------------------------------
    # Generate prediction and explanation
    # ------------------------------------

    if st.button(
        "Generate SHAP Explanation",
        type="primary",
        use_container_width=True
    ):

        st.session_state.pop(
            "shap_explanation_result",
            None
        )

        try:

            with st.spinner(
                "Generating prediction and "
                "SHAP feature contributions..."
            ):

                prediction = predict_single(
                    consumer_id=consumer_id,
                    readings=payload
                )

                explanation = explain_consumer(
                    consumer_id=consumer_id,
                    readings=payload,
                    top_n=top_n
                )

            st.session_state[
                "shap_explanation_result"
            ] = {
                "input_hash": input_hash,
                "prediction": prediction,
                "explanation": explanation
            }

        except APIError as error:

            show_api_error(error)

    # ------------------------------------
    # Retrieve current explanation
    # ------------------------------------

    saved = st.session_state.get(
        "shap_explanation_result"
    )

    if not saved:

        return

    if saved["input_hash"] != input_hash:

        return

    prediction = saved["prediction"]

    explanation = saved["explanation"]

    # ------------------------------------
    # Prediction result
    # ------------------------------------

    render_prediction_result(
        prediction
    )

    st.divider()

    # ------------------------------------
    # Read SHAP response fields
    # ------------------------------------

    base_value = explanation.get(
        "base_value"
    )

    raw_model_score = explanation.get(
        "raw_model_score"
    )

    reconstructed_score = explanation.get(
        "reconstructed_score",
        explanation.get(
            "reconstructed_raw_score"
        )
    )

    total_features = explanation.get(
        "total_features",
        explanation.get("n_features")
    )

    contributions = explanation.get(
        "top_features",
        explanation.get(
            "feature_contributions",
            explanation.get("contributions")
        )
    )

    # Protect against unexpected API schema

    if any(
        value is None
        for value in [
            base_value,
            raw_model_score,
            reconstructed_score,
            total_features,
            contributions
        ]
    ):

        st.error(
            "The SHAP response schema does not "
            "match the frontend configuration."
        )

        st.write(
            "Available response fields:",
            list(explanation.keys())
        )

        return

    shap_data = pd.DataFrame(
        contributions
    )

    required_columns = {
        "feature",
        "feature_value",
        "shap_value",
        "absolute_shap"
    }

    if (
        shap_data.empty
        or not required_columns.issubset(
            shap_data.columns
        )
    ):

        st.error(
            "Unexpected SHAP contribution format."
        )

        return

    # ------------------------------------
    # Explanation summary
    # ------------------------------------

    st.subheader("SHAP Explanation Summary")

    render_explanation_summary(
        base_value=float(base_value),
        raw_model_score=float(raw_model_score),
        reconstructed_score=float(
            reconstructed_score
        ),
        total_features=total_features
    )

    st.info(
        "SHAP values explain the raw model score. "
        "They are not percentage changes in the "
        "calibrated risk probability."
    )

    # ------------------------------------
    # Contribution charts
    # ------------------------------------

    st.subheader("Feature Contribution Analysis")

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            shap_contribution_chart(
                shap_data
            ),
            use_container_width=True
        )

    with right:

        st.plotly_chart(
            local_feature_importance_chart(
                shap_data
            ),
            use_container_width=True
        )

    st.caption(
        "Orange: increases raw model score. "
        "Blue: decreases raw model score."
    )

    # ------------------------------------
    # Waterfall visualization
    # ------------------------------------

    st.subheader("SHAP Waterfall Analysis")

    st.plotly_chart(
        shap_waterfall_chart(
            data=shap_data,
            base_value=base_value,
            raw_model_score=raw_model_score
        ),
        use_container_width=True
    )

    st.caption(
        "Other Features represents the combined "
        "remaining contributions outside the "
        "displayed top features."
    )

    # ------------------------------------
    # Contribution direction summary
    # ------------------------------------

    st.subheader("Contribution Direction")

    positive_count = int(
        (shap_data["shap_value"] > 0).sum()
    )

    negative_count = int(
        (shap_data["shap_value"] < 0).sum()
    )

    neutral_count = int(
        (shap_data["shap_value"] == 0).sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Score-Increasing Features",
        positive_count
    )

    col2.metric(
        "Score-Decreasing Features",
        negative_count
    )

    col3.metric(
        "Neutral Features",
        neutral_count
    )

    st.caption(
        "Counts refer only to the displayed "
        "top features."
    )

    # ------------------------------------
    # Detailed feature table
    # ------------------------------------

    st.subheader("Detailed Feature Analysis")

    display = shap_data.copy()

    display["feature_name"] = (
        display["feature"]
        .map(format_feature_name)
    )

    display["direction"] = (
        display["shap_value"]
        .map(shap_direction)
    )

    display = display.sort_values(
        "absolute_shap",
        ascending=False
    )

    st.dataframe(
        display[
            [
                "feature_name",
                "feature_value",
                "shap_value",
                "absolute_shap",
                "direction"
            ]
        ],
        hide_index=True,
        use_container_width=True,
        column_config={

            "feature_name": "Feature",

            "feature_value": (
                st.column_config.NumberColumn(
                    "Processed Feature Value",
                    format="%.4f"
                )
            ),

            "shap_value": (
                st.column_config.NumberColumn(
                    "SHAP Value",
                    format="%.4f"
                )
            ),

            "absolute_shap": (
                st.column_config.NumberColumn(
                    "Absolute Impact",
                    format="%.4f"
                )
            ),

            "direction": "Contribution Direction"
        }
    )

    st.caption(
        "Feature values are taken from the "
        "processed model input and may differ "
        "from original consumption units."
    )

    # ------------------------------------
    # Download explanation reports
    # ------------------------------------

    st.divider()

    st.subheader("Download Explanation Reports")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "Download SHAP Feature Report",
            data=export_prediction_csv(
                display
            ),
            file_name="shap_feature_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "Download Complete Explanation",
            data=json.dumps(
                {
                    "prediction": prediction,
                    "explanation": explanation
                },
                indent=4
            ),
            file_name="consumer_explanation.json",
            mime="application/json",
            use_container_width=True
        )

    st.info(
        explanation.get(
            "disclaimer",
            "Feature contributions explain model "
            "behavior and do not establish "
            "electricity theft."
        )
    )
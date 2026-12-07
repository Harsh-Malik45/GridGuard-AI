import hashlib
import json

import streamlit as st

from api_client import (
    APIError,
    fetch_schema,
    predict_single
)

from components.common import (
    page_header,
    show_api_error,
    show_backend_unavailable
)

from components.cards import (
    render_quality_cards,
    render_prediction_result
)

from components.charts import (
    consumption_chart,
    monthly_consumption_chart,
    data_quality_chart
)

from utils.data_utils import (
    create_single_template,
    read_single_csv,
    calculate_data_quality,
    readings_to_payload,
    prepare_consumption_dataframe
)

# ----------------------------------------
# Fetch required backend schema
# ----------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def load_schema():

    return fetch_schema()

# ----------------------------------------
# Render single prediction page
# ----------------------------------------

def render(is_healthy):

    page_header(
        "Single Consumer Prediction",
        "Analyze electricity consumption and "
        "estimate risk for inspection prioritization."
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
    # Input requirements
    # ------------------------------------

    with st.expander(
        "Input Requirements",
        expanded=False
    ):

        st.write(
            f"Required readings: {len(required_dates):,}"
        )

        st.write(
            f"Start date: {required_dates[0]}"
        )

        st.write(
            f"End date: {required_dates[-1]}"
        )

        st.write(
            f"Minimum observed readings: "
            f"{minimum_observed}"
        )

        st.write(
            "Missing consumption values are allowed."
        )

        st.write(
            "Negative and infinite values are not allowed."
        )

    st.download_button(
        label="Download CSV Template",
        data=create_single_template(required_dates),
        file_name="single_consumer_template.csv",
        mime="text/csv"
    )

    st.divider()

    # ------------------------------------
    # Consumer information
    # ------------------------------------

    st.subheader("Consumer Information")

    consumer_id = st.text_input(
        "Consumer Identifier",
        value="DEMO_001",
        max_chars=100
    ).strip()

    uploaded_file = st.file_uploader(
        "Upload Electricity Consumption CSV",
        type=["csv"],
        key="single_consumer_upload"
    )

    if uploaded_file is None:

        st.info(
            "Upload a CSV file to begin analysis."
        )

        return

    if not consumer_id:

        st.error(
            "Consumer identifier is required."
        )

        return

    # ------------------------------------
    # Validate uploaded data
    # ------------------------------------

    try:

        file_content = uploaded_file.getvalue()

        readings = read_single_csv(
            file_content,
            required_dates
        )

    except (ValueError, UnicodeError) as error:

        st.error(
            "Unable to process the CSV file. "
            "Check its dates and consumption values."
        )

        return

    st.success(
        "Consumption data validated successfully."
    )

    # ------------------------------------
    # Data quality analysis
    # ------------------------------------

    st.subheader("Data Quality Analysis")

    quality = calculate_data_quality(
        readings
    )

    render_quality_cards(quality)

    if (
        quality["available_readings"]
        < minimum_observed
    ):

        st.warning(
            "This consumer has insufficient "
            "observed readings. The backend "
            "will return an insufficient-data result."
        )

    chart_data = prepare_consumption_dataframe(
        readings
    )

    # ------------------------------------
    # Consumption visualization
    # ------------------------------------

    st.subheader("Consumption Analysis")

    st.plotly_chart(
        consumption_chart(chart_data),
        use_container_width=True
    )

    left, right = st.columns([2, 1])

    with left:

        st.plotly_chart(
            monthly_consumption_chart(chart_data),
            use_container_width=True
        )

    with right:

        st.plotly_chart(
            data_quality_chart(quality),
            use_container_width=True
        )

    with st.expander("Preview Consumption Data"):

        st.dataframe(
            chart_data,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # ------------------------------------
    # Prepare prediction input
    # ------------------------------------

    payload = readings_to_payload(
        readings
    )

    input_hash = hashlib.sha256(
        json.dumps(
            {
                "consumer_id": consumer_id,
                "readings": payload
            },
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()

    # ------------------------------------
    # Run prediction
    # ------------------------------------

    if st.button(
        "Run Risk Prediction",
        type="primary",
        use_container_width=True
    ):

        st.session_state.pop(
            "single_prediction_result",
            None
        )

        try:

            with st.spinner(
                "Analyzing consumption patterns..."
            ):

                result = predict_single(
                    consumer_id=consumer_id,
                    readings=payload
                )

            st.session_state[
                "single_prediction_result"
            ] = {
                "input_hash": input_hash,
                "result": result
            }

        except APIError as error:

            show_api_error(error)

    # ------------------------------------
    # Display current prediction result
    # ------------------------------------

    saved = st.session_state.get(
        "single_prediction_result"
    )

    if (
        saved
        and saved["input_hash"] == input_hash
    ):

        result = saved["result"]

        render_prediction_result(result)

        st.download_button(
            label="Download Prediction Result",
            data=json.dumps(
                result,
                indent=4
            ),
            file_name="prediction_result.json",
            mime="application/json"
        )
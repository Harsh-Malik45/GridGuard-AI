import hashlib

import pandas as pd
import streamlit as st

from api_client import (
    APIError,
    fetch_schema,
    predict_bulk
)

from config import DISCLAIMER

from components.common import (
    page_header,
    show_api_error,
    show_backend_unavailable
)

from components.cards import (
    render_bulk_summary
)

from components.charts import (
    prediction_distribution_chart,
    risk_distribution_chart,
    inspection_priority_chart
)

from utils.data_utils import (
    create_bulk_template,
    validate_bulk_csv,
    calculate_bulk_quality,
    export_prediction_csv
)

# ----------------------------------------
# Backend schema
# ----------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def load_schema():

    return fetch_schema()

# ----------------------------------------
# Render bulk prediction page
# ----------------------------------------

def render(is_healthy):

    page_header(
        "Bulk Consumer Prediction",
        "Analyze multiple electricity consumers "
        "and prioritize records for human review."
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

    max_consumers = schema.get(
        "max_bulk_consumers",
        1000
    )

    max_upload_mb = schema.get(
        "max_upload_size_mb",
        20
    )

    # ------------------------------------
    # Input requirements
    # ------------------------------------

    with st.expander("CSV Input Requirements"):

        st.write(
            f"Maximum consumers: {max_consumers:,}"
        )

        st.write(
            f"Maximum upload size: {max_upload_mb} MB"
        )

        st.write(
            f"Required daily readings: "
            f"{len(required_dates):,}"
        )

        st.write(
            f"Required dates: {required_dates[0]} "
            f"to {required_dates[-1]}"
        )

        st.write(
            "The CSV must contain a consumer_id "
            "column and all required date columns."
        )

        st.write(
            "Blank consumption readings are allowed."
        )

    st.download_button(
        label="Download Bulk CSV Template",
        data=create_bulk_template(
            required_dates
        ),
        file_name="bulk_consumer_template.csv",
        mime="text/csv"
    )

    st.divider()

    # ------------------------------------
    # Upload dataset
    # ------------------------------------

    st.subheader("Upload Consumer Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="bulk_consumer_upload"
    )

    if uploaded_file is None:

        st.info(
            "Upload a consumer dataset "
            "to begin batch analysis."
        )

        return

    file_content = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        file_content
    ).hexdigest()

    # ------------------------------------
    # Validate dataset
    # ------------------------------------

    try:

        data = validate_bulk_csv(
            file_content=file_content,
            required_dates=required_dates,
            max_consumers=max_consumers,
            max_upload_mb=max_upload_mb
        )

    except (ValueError, UnicodeError) as error:

        st.error(
            "Invalid CSV. Check the required "
            "columns, consumer IDs and readings."
        )

        return

    st.success(
        "Consumer dataset validated successfully."
    )

    # ------------------------------------
    # Dataset quality
    # ------------------------------------

    st.subheader("Dataset Quality")

    quality = calculate_bulk_quality(
        data,
        minimum_observed
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Consumers",
        f"{quality['total_consumers']:,}"
    )

    col2.metric(
        "Eligible Consumers",
        f"{quality['eligible_consumers']:,}"
    )

    col3.metric(
        "Insufficient Data",
        f"{quality['insufficient_consumers']:,}"
    )

    col4.metric(
        "Missing Readings",
        f"{quality['missing_percentage']:.2f}%"
    )

    if quality["insufficient_consumers"]:

        st.warning(
            "Some consumers have insufficient "
            "observed readings and will not "
            "receive risk probabilities."
        )

    with st.expander("Preview Uploaded Dataset"):

        st.dataframe(
            data.iloc[:10, :12],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Showing the first 10 consumers "
            "and first 12 columns."
        )

    st.divider()

    # ------------------------------------
    # Run bulk prediction
    # ------------------------------------

    if st.button(
        "Run Bulk Prediction",
        type="primary",
        use_container_width=True
    ):

        st.session_state.pop(
            "bulk_prediction_result",
            None
        )

        try:

            with st.spinner(
                "Analyzing consumer dataset..."
            ):

                normalized_csv = data.to_csv(
                    index=False
                ).encode("utf-8")

                result = predict_bulk(
                    file_name="consumers.csv",
                    file_content=normalized_csv
                )

            st.session_state[
                "bulk_prediction_result"
            ] = {
                "file_hash": file_hash,
                "result": result
            }

        except APIError as error:

            show_api_error(error)

    # ------------------------------------
    # Retrieve current prediction
    # ------------------------------------

    saved = st.session_state.get(
        "bulk_prediction_result"
    )

    if not saved:

        return

    if saved["file_hash"] != file_hash:

        return

    result = saved["result"]

    summary = result["summary"]

    predictions = pd.DataFrame(
        result["predictions"]
    )

    predictions["risk_probability"] = (
        pd.to_numeric(
            predictions["risk_probability"],
            errors="coerce"
        )
    )

    st.success(
        "Bulk prediction completed successfully."
    )

    # ------------------------------------
    # Summary cards
    # ------------------------------------

    st.subheader("Prediction Summary")

    render_bulk_summary(summary)

    # ------------------------------------
    # Prediction charts
    # ------------------------------------

    st.subheader("Risk Analytics")

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            prediction_distribution_chart(
                summary
            ),
            use_container_width=True
        )

    with right:

        if predictions[
            "risk_probability"
        ].notna().any():

            st.plotly_chart(
                risk_distribution_chart(
                    predictions
                ),
                use_container_width=True
            )

        else:

            st.info(
                "No risk probabilities are "
                "available for this dataset."
            )

    # ------------------------------------
    # Inspection prioritization
    # ------------------------------------

    st.subheader("Inspection Prioritization")

    if summary["flagged_consumers"] > 0:

        top_n = st.selectbox(
            "Maximum consumers to display",
            options=[5, 10, 15, 20],
            index=2
        )

        st.plotly_chart(
            inspection_priority_chart(
                predictions,
                top_n=top_n
            ),
            use_container_width=True
        )

        st.caption(
            "Higher scores indicate higher "
            "estimated risk, not confirmed theft."
        )

    else:

        st.info(
            "No consumers were flagged "
            "for inspection."
        )

    # ------------------------------------
    # Search and filters
    # ------------------------------------

    st.subheader("Consumer Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:

        search = st.text_input(
            "Search Consumer ID"
        )

    with col2:

        status_filter = st.selectbox(
            "Prediction Status",
            [
                "All",
                "Flagged for Inspection",
                "Not Flagged",
                "Insufficient Data"
            ]
        )

    with col3:

        sort_order = st.selectbox(
            "Sort Results",
            [
                "Highest Risk First",
                "Lowest Risk First",
                "Consumer ID"
            ]
        )

    filtered = predictions.copy()

    if search:

        filtered = filtered[
            filtered["consumer_id"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
        ]

    if status_filter != "All":

        filtered = filtered[
            filtered["status"] == status_filter
        ]

    if sort_order == "Highest Risk First":

        filtered = filtered.sort_values(
            "risk_probability",
            ascending=False,
            na_position="last"
        )

    elif sort_order == "Lowest Risk First":

        filtered = filtered.sort_values(
            "risk_probability",
            ascending=True,
            na_position="last"
        )

    else:

        filtered = filtered.sort_values(
            "consumer_id"
        )

    # ------------------------------------
    # Results table
    # ------------------------------------

    display = filtered.copy()

    display["risk_percentage"] = (
        display["risk_probability"] * 100
    )

    display = display[
        [
            "consumer_id",
            "risk_percentage",
            "status",
            "available_readings",
            "missing_readings",
            "missing_percentage"
        ]
    ]

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        column_config={

            "consumer_id": "Consumer ID",

            "risk_percentage": (
                st.column_config.ProgressColumn(
                    "Estimated Risk",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%"
                )
            ),

            "status": "Prediction Status",

            "available_readings": "Available",

            "missing_readings": "Missing",

            "missing_percentage": (
                st.column_config.NumberColumn(
                    "Missing %",
                    format="%.2f%%"
                )
            )
        }
    )

    st.caption(
        f"Showing {len(filtered):,} of "
        f"{len(predictions):,} consumers."
    )

    # ------------------------------------
    # Download reports
    # ------------------------------------

    st.divider()

    st.subheader("Download Prediction Reports")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.download_button(
            "Download All Results",
            data=export_prediction_csv(
                predictions
            ),
            file_name="bulk_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "Download Filtered Results",
            data=export_prediction_csv(
                filtered
            ),
            file_name="filtered_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col3:

        flagged = predictions[
            predictions["status"]
            == "Flagged for Inspection"
        ]

        st.download_button(
            "Download Inspection List",
            data=export_prediction_csv(
                flagged
            ),
            file_name="inspection_review_list.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=flagged.empty
        )

    st.info(DISCLAIMER)
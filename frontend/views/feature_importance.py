import json

import numpy as np
import pandas as pd
import streamlit as st

from api_client import (
    APIError,
    fetch_feature_importance
)

from components.common import (
    page_header,
    show_api_error,
    show_backend_unavailable
)

from components.cards import (
    render_feature_importance_summary
)

from components.charts import (
    global_shap_importance_chart,
    cumulative_importance_chart,
    group_importance_chart,
    error_group_comparison_chart
)

from utils.formatters import (
    format_feature_name
)

from utils.data_utils import (
    export_prediction_csv
)


# ----------------------------------------
# Cache global explainability results
# ----------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def load_feature_importance():

    return fetch_feature_importance()


# ----------------------------------------
# Normalize API column names
# ----------------------------------------

def normalize_importance(data):

    data = data.copy()

    data.columns = [
        str(column).strip().lower()
        for column in data.columns
    ]

    aliases = {

        "feature": [
            "feature_name",
            "feature_names"
        ],

        "mean_abs_shap": [
            "mean_absolute_shap",
            "mean_abs_shap_value",
            "mean_absolute_shap_value",
            "mean_abs_shap_values"
        ],

        "group": [
            "classification_group",
            "prediction_group",
            "error_group",
            "outcome"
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

    if "mean_abs_shap" in data.columns:

        data["mean_abs_shap"] = pd.to_numeric(
            data["mean_abs_shap"],
            errors="coerce"
        )

        valid = (
            np.isfinite(data["mean_abs_shap"])
            & data["mean_abs_shap"].ge(0)
        )

        data = data.loc[valid].copy()

    if "group" in data.columns:

        data["group"] = (
            data["group"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        data["group"] = data["group"].replace({

            "TRUE POSITIVE": "TP",
            "TRUE NEGATIVE": "TN",
            "FALSE POSITIVE": "FP",
            "FALSE NEGATIVE": "FN",

            "TRUE_POSITIVE": "TP",
            "TRUE_NEGATIVE": "TN",
            "FALSE_POSITIVE": "FP",
            "FALSE_NEGATIVE": "FN"
        })

    return data


# ----------------------------------------
# Global importance tab
# ----------------------------------------

def render_global_importance(data):

    st.subheader("Global SHAP Importance")

    st.write(
        "Mean absolute SHAP values measure "
        "the average magnitude of feature "
        "contributions to the raw model score."
    )

    top_n = st.selectbox(
        "Number of Features",
        options=[5, 10, 15, 20, 30, 50, 100, 140],
        index=3
    )

    st.plotly_chart(
        global_shap_importance_chart(
            data,
            top_n=top_n
        ),
        use_container_width=True
    )

    st.plotly_chart(
        cumulative_importance_chart(data),
        use_container_width=True
    )

    st.caption(
        "Cumulative importance represents "
        "the share of summed mean absolute "
        "SHAP values. It does not represent "
        "explained variance or model accuracy."
    )

    st.divider()

    st.subheader("Detailed Feature Rankings")

    ranked = data.sort_values(
        "mean_abs_shap",
        ascending=False
    ).reset_index(drop=True)

    ranked["rank"] = ranked.index + 1

    ranked["feature_label"] = (
        ranked["feature"]
        .map(format_feature_name)
    )

    total_importance = (
        ranked["mean_abs_shap"].sum()
    )

    ranked["importance_percentage"] = (
        ranked["mean_abs_shap"]
        / total_importance * 100
        if total_importance > 0
        else 0
    )

    left, right = st.columns(2)

    with left:

        search = st.text_input(
            "Search Features"
        )

    with right:

        sort_order = st.selectbox(
            "Sort Features",
            [
                "Highest Importance",
                "Lowest Importance",
                "Feature Name"
            ]
        )

    filtered = ranked.copy()

    if search:

        filtered = filtered[
            filtered["feature_label"]
            .str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
            |
            filtered["feature"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
        ]

    if sort_order == "Lowest Importance":

        filtered = filtered.sort_values(
            "mean_abs_shap"
        )

    elif sort_order == "Feature Name":

        filtered = filtered.sort_values(
            "feature_label"
        )

    st.dataframe(
        filtered[
            [
                "rank",
                "feature_label",
                "mean_abs_shap",
                "importance_percentage"
            ]
        ],
        hide_index=True,
        use_container_width=True,
        column_config={

            "rank": "Global Rank",

            "feature_label": "Feature",

            "mean_abs_shap":
                st.column_config.NumberColumn(
                    "Mean Absolute SHAP",
                    format="%.6f"
                ),

            "importance_percentage":
                st.column_config.ProgressColumn(
                    "Importance Share",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%"
                )
        }
    )

    st.caption(
        f"Showing {len(filtered):,} of "
        f"{len(ranked):,} feature records."
    )

    st.download_button(
        "Download Filtered Features",
        data=export_prediction_csv(filtered),
        file_name="filtered_feature_importance.csv",
        mime="text/csv"
    )


# ----------------------------------------
# Group comparison tab
# ----------------------------------------

def render_group_comparison(
    global_data,
    group_data
):

    st.subheader(
        "Classification Group Comparison"
    )

    required = {
        "feature",
        "group",
        "mean_abs_shap"
    }

    if (
        group_data.empty
        or not required.issubset(
            group_data.columns
        )
    ):

        st.warning(
            "Group importance data is unavailable "
            "or its schema requires verification."
        )

        return

    st.markdown(
        """
        - **TP:** Positive-labelled consumers correctly flagged.
        - **TN:** Normal-labelled consumers correctly not flagged.
        - **FP:** Normal-labelled consumers incorrectly flagged.
        - **FN:** Positive-labelled consumers missed by the model.
        """
    )

    available_groups = sorted(
        group_data["group"].unique().tolist()
    )

    selected_groups = st.multiselect(
        "Select Classification Groups",
        options=available_groups,
        default=available_groups
    )

    top_n = st.selectbox(
        "Number of Features to Compare",
        options=[5, 10, 15, 20],
        index=1
    )

    if not selected_groups:

        st.info(
            "Select at least one classification group."
        )

        return

    selected_features = (
        global_data.nlargest(
            top_n,
            "mean_abs_shap"
        )["feature"].tolist()
    )

    selected_data = group_data[
        group_data["group"].isin(
            selected_groups
        )
    ]

    st.plotly_chart(
        group_importance_chart(
            selected_data,
            selected_features
        ),
        use_container_width=True
    )

    st.subheader("Group Importance Table")

    comparison = selected_data[
        selected_data["feature"].isin(
            selected_features
        )
    ].pivot_table(
        index="feature",
        columns="group",
        values="mean_abs_shap",
        aggfunc="mean"
    )

    comparison = comparison.reindex(
        selected_features
    ).reset_index()

    comparison["feature"] = (
        comparison["feature"]
        .map(format_feature_name)
    )

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Group importance differences describe "
        "model behavior on the evaluated samples. "
        "They do not establish causal relationships."
    )


# ----------------------------------------
# Classification error analysis tab
# ----------------------------------------

def render_error_analysis(group_data):

    st.subheader(
        "Classification Error Analysis"
    )

    required = {
        "feature",
        "group",
        "mean_abs_shap"
    }

    if (
        group_data.empty
        or not required.issubset(
            group_data.columns
        )
    ):

        st.warning(
            "Classification group data is unavailable."
        )

        return

    comparison_type = st.radio(
        "Select Error Comparison",
        [
            "False Positives vs True Negatives",
            "False Negatives vs True Positives"
        ]
    )

    if comparison_type == (
        "False Positives vs True Negatives"
    ):

        first_group = "FP"

        second_group = "TN"

        st.write(
            "Compare feature importance for "
            "incorrectly flagged normal-labelled "
            "consumers against correctly "
            "classified normal-labelled consumers."
        )

    else:

        first_group = "FN"

        second_group = "TP"

        st.write(
            "Compare feature importance for "
            "missed positive-labelled consumers "
            "against correctly flagged "
            "positive-labelled consumers."
        )

    top_n = st.slider(
        "Number of Features",
        min_value=5,
        max_value=30,
        value=15,
        step=5,
        key="error_comparison_top_n"
    )

    fig = error_group_comparison_chart(
        group_data,
        first_group,
        second_group,
        top_n=top_n
    )

    if fig is None:

        st.warning(
            "The selected classification groups "
            "are unavailable in the API response."
        )

        return

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        f"Positive differences indicate higher "
        f"mean absolute SHAP importance in "
        f"{first_group}. Negative differences "
        f"indicate higher importance in "
        f"{second_group}."
    )

    st.warning(
        "These differences identify areas for "
        "further model investigation. They do not "
        "prove why a specific error occurred."
    )


# ----------------------------------------
# Reports tab
# ----------------------------------------

def render_reports(
    response,
    global_data,
    group_data
):

    st.subheader(
        "Feature Importance Reports"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.download_button(
            "Download Global Importance",
            data=export_prediction_csv(
                global_data
            ),
            file_name="global_shap_importance.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "Download Group Importance",
            data=export_prediction_csv(
                group_data
            ),
            file_name="group_shap_importance.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=group_data.empty
        )

    with col3:

        st.download_button(
            "Download Complete Report",
            data=json.dumps(
                response,
                indent=4
            ),
            file_name="feature_importance_report.json",
            mime="application/json",
            use_container_width=True
        )

    with st.expander("Global Importance Data"):

        st.dataframe(
            global_data,
            hide_index=True,
            use_container_width=True
        )

    with st.expander("Classification Group Data"):

        st.dataframe(
            group_data,
            hide_index=True,
            use_container_width=True
        )

    with st.expander("API Response Information"):

        st.write(
            "Response fields:",
            list(response.keys())
        )

        st.write(
            "Global columns:",
            global_data.columns.tolist()
        )

        st.write(
            "Group columns:",
            group_data.columns.tolist()
        )


# ----------------------------------------
# Main feature importance dashboard
# ----------------------------------------

def render(is_healthy):

    page_header(
        "Global Feature Importance",
        "Explore global SHAP contributions "
        "and classification group behavior."
    )

    if not is_healthy:

        show_backend_unavailable()

        return

    try:

        with st.spinner(
            "Loading global explainability results..."
        ):

            response = load_feature_importance()

    except APIError as error:

        show_api_error(error)

        return

    global_data = normalize_importance(
        pd.DataFrame(
            response.get(
                "global_importance",
                []
            )
        )
    )

    group_data = normalize_importance(
        pd.DataFrame(
            response.get(
                "group_importance",
                []
            )
        )
    )

    required = {
        "feature",
        "mean_abs_shap"
    }

    if (
        global_data.empty
        or not required.issubset(
            global_data.columns
        )
    ):

        st.error(
            "Global feature importance data "
            "does not match the expected schema."
        )

        st.write(
            "Available columns:",
            global_data.columns.tolist()
        )

        return

    render_feature_importance_summary(
        global_data,
        group_data
    )

    st.divider()

    tabs = st.tabs([

        "Global Importance",

        "Group Comparison",

        "Error Analysis",

        "Feature Reports"
    ])

    with tabs[0]:

        render_global_importance(
            global_data
        )

    with tabs[1]:

        render_group_comparison(
            global_data,
            group_data
        )

    with tabs[2]:

        render_error_analysis(
            group_data
        )

    with tabs[3]:

        render_reports(
            response,
            global_data,
            group_data
        )

    st.divider()

    st.info(
        response.get(
            "disclaimer",
            "SHAP feature importance explains "
            "model behavior and does not "
            "establish electricity theft."
        )
    )
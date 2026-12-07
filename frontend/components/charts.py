import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import COLORS


# ----------------------------------------
# Common chart styling
# ----------------------------------------

def apply_chart_theme(fig, height=350):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font_color=COLORS["text"],
        height=height,
        margin=dict(
            l=30,
            r=30,
            t=45,
            b=30
        )
    )

    return fig


# ========================================
# SINGLE PREDICTION CHARTS
# ========================================


# ----------------------------------------
# Daily electricity consumption
# ----------------------------------------

def consumption_chart(data):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["consumption"],
            mode="lines",
            name="Consumption",
            connectgaps=False,
            line=dict(
                color=COLORS["primary"],
                width=1.5
            )
        )
    )

    fig.update_layout(
        title="Daily Electricity Consumption",
        xaxis_title="Date",
        yaxis_title="Consumption"
    )

    fig.update_xaxes(
        rangeslider_visible=True
    )

    return apply_chart_theme(
        fig,
        height=420
    )


# ----------------------------------------
# Monthly average consumption
# ----------------------------------------

def monthly_consumption_chart(data):

    monthly = data.copy()

    monthly["month"] = (
        monthly["date"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        monthly.groupby("month", as_index=False)
        ["consumption"]
        .mean()
    )

    fig = px.bar(
        monthly,
        x="month",
        y="consumption",
        title="Monthly Average Consumption",
        color_discrete_sequence=[
            COLORS["primary"]
        ]
    )

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Average Consumption"
    )

    return apply_chart_theme(fig)


# ----------------------------------------
# Data quality chart
# ----------------------------------------

def data_quality_chart(quality):

    fig = go.Figure(
        go.Pie(
            labels=[
                "Available",
                "Missing"
            ],
            values=[
                quality["available_readings"],
                quality["missing_readings"]
            ],
            hole=0.72,
            marker=dict(
                colors=[
                    COLORS["success"],
                    COLORS["warning"]
                ]
            )
        )
    )

    fig.update_layout(
        title="Data Availability",
        annotations=[
            dict(
                text=(
                    f"{100 - quality['missing_percentage']:.1f}%"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font_size=22
            )
        ]
    )

    return apply_chart_theme(fig)


# ----------------------------------------
# Risk probability gauge
# ----------------------------------------

def risk_gauge(probability, threshold):

    probability = float(probability) * 100

    threshold = float(threshold) * 100

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            number={
                "suffix": "%",
                "valueformat": ".2f"
            },
            title={
                "text": "Estimated Risk Probability"
            },
            gauge={
                "axis": {
                    "range": [0, 100]
                },
                "bar": {
                    "color": COLORS["primary"]
                },
                "steps": [
                    {
                        "range": [0, threshold],
                        "color": "#164E3B"
                    },
                    {
                        "range": [threshold, 100],
                        "color": "#59401D"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": COLORS["text"],
                        "width": 4
                    },
                    "thickness": 0.8,
                    "value": threshold
                }
            }
        )
    )

    return apply_chart_theme(
        fig,
        height=320
    )


# ========================================
# BULK PREDICTION CHARTS
# ========================================


# ----------------------------------------
# Prediction distribution
# ----------------------------------------

def prediction_distribution_chart(summary):

    labels = [
        "Flagged for Inspection",
        "Not Flagged",
        "Insufficient Data"
    ]

    values = [
        summary["flagged_consumers"],
        summary["not_flagged_consumers"],
        summary["insufficient_data_consumers"]
    ]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.65,
            sort=False,
            marker=dict(
                colors=[
                    COLORS["warning"],
                    COLORS["success"],
                    COLORS["muted"]
                ]
            )
        )
    )

    fig.update_layout(
        title="Prediction Distribution",
        annotations=[
            dict(
                text=str(
                    summary["total_consumers"]
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font_size=26
            )
        ],
        legend=dict(
            orientation="h",
            y=-0.15
        )
    )

    return apply_chart_theme(
        fig,
        height=380
    )


# ----------------------------------------
# Risk probability distribution
# ----------------------------------------

def risk_distribution_chart(data):

    eligible = data.dropna(
        subset=["risk_probability"]
    ).copy()

    eligible["risk_percentage"] = (
        eligible["risk_probability"] * 100
    )

    fig = px.histogram(
        eligible,
        x="risk_percentage",
        nbins=20,
        title="Risk Probability Distribution",
        color_discrete_sequence=[
            COLORS["primary"]
        ]
    )

    thresholds = (
        eligible["decision_threshold"]
        .dropna()
        .unique()
    )

    if len(thresholds) == 1:

        threshold = float(thresholds[0]) * 100

        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color=COLORS["warning"],
            annotation_text="Decision threshold"
        )

    fig.update_layout(
        xaxis_title="Estimated Risk (%)",
        yaxis_title="Consumers",
        bargap=0.08
    )

    fig.update_xaxes(
        range=[0, 100]
    )

    return apply_chart_theme(
        fig,
        height=380
    )


# ----------------------------------------
# Inspection priority chart
# ----------------------------------------

def inspection_priority_chart(data, top_n=15):

    flagged = data[
        data["status"] == "Flagged for Inspection"
    ].copy()

    flagged = flagged.dropna(
        subset=["risk_probability"]
    )

    flagged = flagged.nlargest(
        top_n,
        "risk_probability"
    )

    flagged["risk_percentage"] = (
        flagged["risk_probability"] * 100
    )

    flagged = flagged.sort_values(
        "risk_percentage"
    )

    fig = px.bar(
        flagged,
        x="risk_percentage",
        y="consumer_id",
        orientation="h",
        title="Highest Estimated Risk Scores",
        color_discrete_sequence=[
            COLORS["warning"]
        ]
    )

    fig.update_layout(
        xaxis_title="Estimated Risk (%)",
        yaxis_title="Consumer Identifier"
    )

    fig.update_xaxes(
        range=[0, 100]
    )

    return apply_chart_theme(
        fig,
        height=max(
            350,
            len(flagged) * 30 + 100
        )
    )


# ========================================
# EXPLAINABLE AI CHARTS
# ========================================

from utils.formatters import format_feature_name


# ----------------------------------------
# Individual SHAP contributions
# ----------------------------------------

def shap_contribution_chart(data):

    plot_data = data.copy()

    plot_data["feature_label"] = (
        plot_data["feature"]
        .map(format_feature_name)
    )

    plot_data = plot_data.sort_values(
        "absolute_shap",
        ascending=True
    )

    colors = [
        COLORS["warning"]
        if value > 0
        else COLORS["primary"]
        if value < 0
        else COLORS["muted"]
        for value in plot_data["shap_value"]
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_data["shap_value"],
            y=plot_data["feature_label"],
            orientation="h",
            marker_color=colors,
            customdata=plot_data[
                ["feature_value"]
            ].to_numpy(),
            hovertemplate=(
                "Feature: %{y}<br>"
                "Processed value: %{customdata[0]:.4f}<br>"
                "SHAP value: %{x:.4f}"
                "<extra></extra>"
            )
        )
    )

    fig.add_vline(
        x=0,
        line_color=COLORS["text"],
        line_dash="dash"
    )

    fig.update_layout(
        title="Individual SHAP Contributions",
        xaxis_title="Impact on Raw Model Score",
        yaxis_title="",
        showlegend=False
    )

    return apply_chart_theme(
        fig,
        height=max(
            400,
            len(plot_data) * 35 + 100
        )
    )



    # ----------------------------------------
# Individual feature importance
# ----------------------------------------

def local_feature_importance_chart(data):

    plot_data = data.copy()

    plot_data["feature_label"] = (
        plot_data["feature"]
        .map(format_feature_name)
    )

    plot_data = plot_data.sort_values(
        "absolute_shap",
        ascending=True
    )

    fig = px.bar(
        plot_data,
        x="absolute_shap",
        y="feature_label",
        orientation="h",
        title="Most Influential Features",
        color_discrete_sequence=[
            COLORS["secondary"]
        ]
    )

    fig.update_layout(
        xaxis_title="Absolute SHAP Value",
        yaxis_title="",
        showlegend=False
    )

    return apply_chart_theme(
        fig,
        height=max(
            400,
            len(plot_data) * 35 + 100
        )
    )

# ----------------------------------------
# SHAP waterfall chart
# ----------------------------------------

def shap_waterfall_chart(
    data,
    base_value,
    raw_model_score
):

    plot_data = data.sort_values(
        "absolute_shap",
        ascending=False
    ).copy()

    labels = [
        format_feature_name(feature)
        for feature in plot_data["feature"]
    ]

    contributions = (
        plot_data["shap_value"]
        .astype(float)
        .tolist()
    )

    # Account for features not included
    # in the returned top-N explanation

    remaining_contribution = (
        float(raw_model_score)
        - float(base_value)
        - sum(contributions)
    )

    x_labels = [
        "Base Value",
        *labels,
        "Other Features",
        "Raw Model Score"
    ]

    y_values = [
        float(base_value),
        *contributions,
        remaining_contribution,
        0
    ]

    measures = [
        "absolute",
        *(["relative"] * len(contributions)),
        "relative",
        "total"
    ]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_values,
            increasing={
                "marker": {
                    "color": COLORS["warning"]
                }
            },
            decreasing={
                "marker": {
                    "color": COLORS["primary"]
                }
            },
            totals={
                "marker": {
                    "color": COLORS["secondary"]
                }
            },
            connector={
                "line": {
                    "color": COLORS["muted"]
                }
            }
        )
    )

    fig.update_layout(
        title="SHAP Waterfall — Raw Model Score",
        yaxis_title="Raw Model Score",
        showlegend=False
    )

    fig.update_xaxes(
        tickangle=-45
    )

    return apply_chart_theme(
        fig,
        height=550
    )


    # ========================================
# MODEL PERFORMANCE CHARTS
# ========================================


# ----------------------------------------
# Classification metrics
# ----------------------------------------

def classification_metrics_chart(metrics):

    metric_names = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "specificity": "Specificity",
        "f1": "F1 Score",
        "f2": "F2 Score",
        "roc_auc": "ROC-AUC",
        "average_precision": "Average Precision"
    }

    records = []

    for key, label in metric_names.items():

        value = metrics.get(key)

        if value is not None:

            records.append({
                "metric": label,
                "score": float(value) * 100
            })

    data = pd.DataFrame(records)

    fig = px.bar(
        data,
        x="score",
        y="metric",
        orientation="h",
        text_auto=".2f",
        title="Classification Performance",
        color_discrete_sequence=[
            COLORS["primary"]
        ]
    )

    fig.update_traces(
        texttemplate="%{x:.2f}%",
        textposition="auto"
    )

    fig.update_layout(
        xaxis_title="Score (%)",
        yaxis_title="",
        showlegend=False
    )

    fig.update_xaxes(range=[0, 100])

    fig.update_yaxes(
        autorange="reversed"
    )

    return apply_chart_theme(
        fig,
        height=460
    )


# ----------------------------------------
# Confusion matrix
# ----------------------------------------

def confusion_matrix_chart(tn, fp, fn, tp):

    matrix = [
        [tn, fp],
        [fn, tp]
    ]

    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Not Flagged", "Flagged"],
            y=["Normal Label", "Theft Label"],
            text=matrix,
            texttemplate="%{text:,}",
            textfont={"size": 22},
            colorscale=[
                [0, "#172338"],
                [0.5, "#2563EB"],
                [1, "#38BDF8"]
            ],
            showscale=False,
            hovertemplate=(
                "Actual: %{y}<br>"
                "Predicted: %{x}<br>"
                "Consumers: %{z:,}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title="Held-out Confusion Matrix",
        xaxis_title="Predicted Classification",
        yaxis_title="Dataset Label"
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    return apply_chart_theme(
        fig,
        height=420
    )


# ----------------------------------------
# Actual vs predicted distribution
# ----------------------------------------

def actual_predicted_chart(tn, fp, fn, tp):

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Actual Dataset Labels",
            x=["Normal / Not Flagged",
               "Theft / Flagged"],
            y=[tn + fp, fn + tp],
            marker_color=COLORS["secondary"]
        )
    )

    fig.add_trace(
        go.Bar(
            name="Model Predictions",
            x=["Normal / Not Flagged",
               "Theft / Flagged"],
            y=[tn + fn, fp + tp],
            marker_color=COLORS["primary"]
        )
    )

    fig.update_layout(
        title="Actual Labels vs Model Predictions",
        barmode="group",
        yaxis_title="Consumers"
    )

    return apply_chart_theme(
        fig,
        height=400
    )


# ----------------------------------------
# Calibration comparison
# ----------------------------------------

def calibration_comparison_chart(
    metric_name,
    raw_value,
    calibrated_value
):

    fig = go.Figure(
        go.Bar(
            x=["Before Calibration",
               "After Calibration"],
            y=[raw_value, calibrated_value],
            marker_color=[
                COLORS["muted"],
                COLORS["primary"]
            ],
            text=[
                f"{raw_value:.4f}",
                f"{calibrated_value:.4f}"
            ],
            textposition="auto"
        )
    )

    fig.update_layout(
        title=f"{metric_name} Comparison",
        yaxis_title=metric_name,
        showlegend=False
    )

    fig.update_yaxes(
        rangemode="tozero"
    )

    return apply_chart_theme(
        fig,
        height=350
    )


# ----------------------------------------
# Model vs random inspection
# ----------------------------------------

def inspection_effectiveness_chart(
    model_detected,
    random_expected
):

    fig = go.Figure(
        go.Bar(
            x=[
                "GridGuard AI",
                "Random Selection"
            ],
            y=[
                model_detected,
                random_expected
            ],
            marker_color=[
                COLORS["primary"],
                COLORS["muted"]
            ],
            text=[
                f"{model_detected:,.0f}",
                f"{random_expected:,.2f}"
            ],
            textposition="auto"
        )
    )

    fig.update_layout(
        title="Model vs Random Inspection",
        yaxis_title="Positive Dataset Labels Captured",
        showlegend=False
    )

    return apply_chart_theme(
        fig,
        height=380
    )

    # ========================================
# GLOBAL FEATURE IMPORTANCE CHARTS
# ========================================


# ----------------------------------------
# Global SHAP importance
# ----------------------------------------

def global_shap_importance_chart(data, top_n=20):

    plot_data = data.nlargest(
        top_n,
        "mean_abs_shap"
    ).copy()

    plot_data["feature_label"] = (
        plot_data["feature"]
        .map(format_feature_name)
    )

    plot_data = plot_data.sort_values(
        "mean_abs_shap"
    )

    fig = px.bar(
        plot_data,
        x="mean_abs_shap",
        y="feature_label",
        orientation="h",
        title="Global SHAP Feature Importance",
        color_discrete_sequence=[
            COLORS["primary"]
        ]
    )

    fig.update_layout(
        xaxis_title="Mean Absolute SHAP Value",
        yaxis_title="",
        showlegend=False
    )

    return apply_chart_theme(
        fig,
        height=max(
            400,
            len(plot_data) * 30 + 100
        )
    )


# ----------------------------------------
# Cumulative feature importance
# ----------------------------------------

def cumulative_importance_chart(data):

    plot_data = data.sort_values(
        "mean_abs_shap",
        ascending=False
    ).copy()

    total = plot_data["mean_abs_shap"].sum()

    plot_data["feature_rank"] = range(
        1,
        len(plot_data) + 1
    )

    plot_data["cumulative_importance"] = (
        plot_data["mean_abs_shap"].cumsum()
        / total * 100
        if total > 0
        else 0
    )

    fig = px.line(
        plot_data,
        x="feature_rank",
        y="cumulative_importance",
        title="Cumulative SHAP Importance",
        color_discrete_sequence=[
            COLORS["primary"]
        ]
    )

    fig.add_hline(
        y=80,
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text="80% of total importance"
    )

    fig.update_layout(
        xaxis_title="Number of Ranked Features",
        yaxis_title="Cumulative Importance (%)"
    )

    fig.update_yaxes(
        range=[0, 105]
    )

    return apply_chart_theme(
        fig,
        height=400
    )


# ----------------------------------------
# Classification group comparison
# ----------------------------------------

def group_importance_chart(
    data,
    selected_features
):

    plot_data = data[
        data["feature"].isin(
            selected_features
        )
    ].copy()

    plot_data["feature_label"] = (
        plot_data["feature"]
        .map(format_feature_name)
    )

    fig = px.bar(
        plot_data,
        x="mean_abs_shap",
        y="feature_label",
        color="group",
        orientation="h",
        barmode="group",
        title="SHAP Importance by Classification Group"
    )

    fig.update_layout(
        xaxis_title="Mean Absolute SHAP Value",
        yaxis_title="",
        legend_title="Classification Group"
    )

    return apply_chart_theme(
        fig,
        height=max(
            450,
            len(selected_features) * 65 + 100
        )
    )


# ----------------------------------------
# Classification error comparison
# ----------------------------------------

def error_group_comparison_chart(
    data,
    first_group,
    second_group,
    top_n=15
):

    selected = data[
        data["group"].isin(
            [first_group, second_group]
        )
    ]

    comparison = selected.pivot_table(
        index="feature",
        columns="group",
        values="mean_abs_shap",
        aggfunc="mean"
    )

    if not {
        first_group,
        second_group
    }.issubset(comparison.columns):

        return None

    comparison = comparison.dropna(
        subset=[first_group, second_group]
    )

    if comparison.empty:

        return None

    comparison["difference"] = (
        comparison[first_group]
        - comparison[second_group]
    )

    comparison["absolute_difference"] = (
        comparison["difference"].abs()
    )

    comparison = comparison.nlargest(
        top_n,
        "absolute_difference"
    ).reset_index()

    comparison["feature_label"] = (
        comparison["feature"]
        .map(format_feature_name)
    )

    comparison = comparison.sort_values(
        "absolute_difference"
    )

    colors = [
        COLORS["warning"]
        if value > 0
        else COLORS["primary"]
        for value in comparison["difference"]
    ]

    fig = go.Figure(
        go.Bar(
            x=comparison["difference"],
            y=comparison["feature_label"],
            orientation="h",
            marker_color=colors
        )
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=COLORS["text"]
    )

    fig.update_layout(
        title=f"{first_group} vs {second_group}",
        xaxis_title=(
            f"Mean Absolute SHAP Difference "
            f"({first_group} - {second_group})"
        ),
        yaxis_title=""
    )

    return apply_chart_theme(
        fig,
        height=max(
            400,
            len(comparison) * 35 + 100
        )
    )

    # ========================================
# SYSTEM PERFORMANCE CHARTS
# ========================================


# ----------------------------------------
# Inference latency comparison
# ----------------------------------------

def inference_latency_chart(data):

    fig = px.bar(
        data,
        x="operation",
        y="latency_seconds",
        color="operation",
        text_auto=".3f",
        title="Average Inference Latency",
        color_discrete_sequence=[
            COLORS["primary"],
            COLORS["secondary"]
        ]
    )

    fig.update_layout(
        xaxis_title="",
        yaxis_title="Latency (Seconds)",
        showlegend=False
    )

    fig.update_yaxes(
        rangemode="tozero"
    )

    return apply_chart_theme(
        fig,
        height=380
    )


# ----------------------------------------
# Bulk throughput chart
# ----------------------------------------

def bulk_throughput_chart(data):

    plot_data = data.sort_values(
        "batch_size"
    ).copy()

    plot_data["batch_label"] = (
        plot_data["batch_size"]
        .astype(str)
    )

    fig = px.bar(
        plot_data,
        x="batch_label",
        y="throughput",
        text_auto=".2f",
        title="Bulk Inference Throughput",
        color_discrete_sequence=[
            COLORS["primary"]
        ]
    )

    fig.update_layout(
        xaxis_title="Batch Size",
        yaxis_title="Consumers per Second",
        showlegend=False
    )

    fig.update_xaxes(type="category")

    return apply_chart_theme(
        fig,
        height=400
    )


# ----------------------------------------
# Bulk execution time
# ----------------------------------------

def bulk_execution_time_chart(data):

    plot_data = data.sort_values(
        "batch_size"
    ).copy()

    fig = px.line(
        plot_data,
        x="batch_size",
        y="execution_seconds",
        markers=True,
        title="Bulk Inference Scalability",
        color_discrete_sequence=[
            COLORS["secondary"]
        ]
    )

    fig.update_layout(
        xaxis_title="Number of Consumers",
        yaxis_title="Execution Time (Seconds)"
    )

    fig.update_yaxes(
        rangemode="tozero"
    )

    return apply_chart_theme(
        fig,
        height=400
    )


# ----------------------------------------
# API health response times
# ----------------------------------------

def api_response_time_chart(data):

    fig = px.line(
        data,
        x="check",
        y="response_ms",
        markers=True,
        title="Health Endpoint Response Time",
        color_discrete_sequence=[
            COLORS["success"]
        ]
    )

    fig.update_layout(
        xaxis_title="Successful Health Check",
        yaxis_title="Response Time (ms)"
    )

    fig.update_yaxes(
        rangemode="tozero"
    )

    return apply_chart_theme(
        fig,
        height=350
    )
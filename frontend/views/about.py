
from html import escape
from textwrap import dedent

import pandas as pd
import streamlit as st

from config import (
    APP_NAME,
    APP_VERSION,
    DISCLAIMER
)


# ========================================
# PROJECT INFORMATION
# ========================================

TECHNOLOGY_STACK = [
    (
        "Python",
        "Core programming language for machine "
        "learning and application development."
    ),
    (
        "Streamlit",
        "Interactive frontend dashboard and "
        "data visualization interface."
    ),
    (
        "FastAPI",
        "REST API backend for model inference "
        "and application services."
    ),
    (
        "LightGBM",
        "Gradient boosting classification model "
        "for electricity risk estimation."
    ),
    (
        "Scikit-learn",
        "Preprocessing, model evaluation, "
        "optimization and probability calibration."
    ),
    (
        "SHAP",
        "Local and global machine learning "
        "explainability."
    ),
    (
        "Imbalanced-learn",
        "Training-time class imbalance handling "
        "using SMOTE."
    ),
    (
        "Pandas",
        "Structured data processing and "
        "feature engineering."
    ),
    (
        "NumPy",
        "Numerical computation and "
        "array operations."
    ),
    (
        "Plotly",
        "Interactive charts and "
        "dashboard visualizations."
    ),
    (
        "Joblib",
        "Serialization and loading of "
        "trained model artifacts."
    ),
    (
        "Pydantic",
        "API request validation and "
        "response schemas."
    ),
    (
        "Pytest",
        "Automated backend testing "
        "and verification."
    ),
    (
        "Git and GitHub",
        "Version control and "
        "project collaboration."
    )
]


ARCHITECTURE = [
    (
        "Electricity Consumption Data",
        "Daily electricity readings supplied "
        "through CSV files."
    ),
    (
        "Streamlit Frontend",
        "Data upload, validation, predictions "
        "and interactive dashboards."
    ),
    (
        "FastAPI Backend",
        "Request validation, API routing "
        "and inference services."
    ),
    (
        "Production Inference Pipeline",
        "Missing-data handling, feature "
        "engineering and preprocessing."
    ),
    (
        "LightGBM Classification Model",
        "Generates raw model scores and "
        "uncalibrated probabilities."
    ),
    (
        "Probability Calibration",
        "Sigmoid calibration and frozen "
        "decision threshold."
    ),
    (
        "Risk Screening Results",
        "Estimated risk, inspection status "
        "and human verification."
    )
]


# ========================================
# COMPACT HERO SECTION
# ========================================

def render_hero():

    html = f"""
    <div class="about-hero">

        <div class="about-header">

            <div class="about-logo">
                ⚡
            </div>

            <div class="about-heading">

                <div class="about-title">
                    {escape(APP_NAME)}
                </div>

                <div class="about-tagline">
                    Intelligent Electricity Risk Screening
                </div>

            </div>

            <div class="about-version">
                v{escape(APP_VERSION)}
            </div>

        </div>

        <div class="about-description">
            Machine learning, electricity consumption
            analytics and explainable decision support.
        </div>

    </div>
    """

    st.html(html)


# ========================================
# PROJECT HIGHLIGHTS
# ========================================

def render_project_highlights():

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Consumer Records",
        "42,372"
    )

    col2.metric(
        "Daily Readings",
        "1,034"
    )

    col3.metric(
        "Engineered Features",
        "123"
    )

    col4.metric(
        "Processed Features",
        "140"
    )

    st.caption(
        "Historical dataset and model statistics "
        "from the completed training and evaluation phases."
    )


# ========================================
# PROJECT OVERVIEW
# ========================================

def render_overview():

    st.subheader("Project Introduction")

    st.write(
        "GridGuard AI is an end-to-end machine "
        "learning application developed to analyze "
        "electricity consumption patterns and identify "
        "consumers whose historical readings indicate "
        "an elevated estimated risk of electricity theft."
    )

    # ------------------------------------
    # Problem statement
    # ------------------------------------

    st.subheader("Problem Statement")

    st.write(
        "Electricity distribution companies can face "
        "non-technical losses caused by unauthorized "
        "electricity consumption, metering irregularities "
        "and other operational issues. Manually inspecting "
        "every consumer can be expensive and inefficient."
    )

    st.write(
        "GridGuard AI addresses this challenge by "
        "providing data-driven risk screening that "
        "can help prioritize consumers for further "
        "human review."
    )

    # ------------------------------------
    # Project objectives
    # ------------------------------------

    st.subheader("Project Objectives")

    st.markdown(
        dedent("""
        - Analyze historical electricity consumption.
        - Handle incomplete consumption records.
        - Extract meaningful consumption features.
        - Compare and optimize machine learning models.
        - Address class imbalance during training.
        - Generate calibrated risk estimates.
        - Explain model predictions using SHAP.
        - Provide an interactive decision-support dashboard.
        """).strip()
    )

    st.divider()

    # ------------------------------------
    # Dataset information
    # ------------------------------------

    st.subheader("Dataset Information")

    dataset = pd.DataFrame([
        ["Total Consumers", "42,372"],
        ["Training Consumers", "33,897"],
        ["Held-out Test Consumers", "8,475"],
        ["Daily Readings per Consumer", "1,034"],
        ["Start Date", "2014-01-01"],
        ["End Date", "2016-10-31"],
        ["Target Type", "Binary Classification"],
        ["Target Column", "FLAG"],
        ["Normal Label", "0"],
        ["Theft Label", "1"]
    ], columns=[
        "Dataset Property",
        "Description"
    ])

    st.dataframe(
        dataset,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # ------------------------------------
    # Application capabilities
    # ------------------------------------

    st.subheader("Application Capabilities")

    capabilities = [
        (
            "Single Consumer Prediction",
            "Analyze individual consumption records "
            "and estimate risk."
        ),
        (
            "Bulk Consumer Prediction",
            "Analyze multiple consumers through "
            "CSV uploads."
        ),
        (
            "Explainable AI",
            "Understand individual model outputs "
            "using SHAP contributions."
        ),
        (
            "Model Performance",
            "Explore historical held-out evaluation "
            "and calibration results."
        ),
        (
            "Global Feature Importance",
            "Analyze overall model behavior and "
            "classification group differences."
        ),
        (
            "System Health",
            "Inspect backend readiness and "
            "historical inference benchmarks."
        )
    ]

    # Compact two-column layout
    for index in range(
        0,
        len(capabilities),
        2
    ):

        columns = st.columns(2)

        for column, capability in zip(
            columns,
            capabilities[index:index + 2]
        ):

            title, description = capability

            with column:

                with st.container(border=True):

                    st.markdown(f"**{title}**")

                    st.caption(description)


# ========================================
# SYSTEM ARCHITECTURE
# ========================================

def render_architecture():

    st.subheader("Application Architecture")

    st.write(
        "GridGuard AI follows a modular architecture "
        "that separates the frontend, backend and "
        "machine learning inference components."
    )

    nodes = []

    for index, (title, description) in enumerate(
        ARCHITECTURE
    ):

        nodes.append(
            f"""
            <div class="architecture-node">

                <div class="architecture-title">
                    {escape(title)}
                </div>

                <div class="architecture-description">
                    {escape(description)}
                </div>

            </div>
            """
        )

        if index < len(ARCHITECTURE) - 1:

            nodes.append(
                '<div class="architecture-arrow">'
                '↓'
                '</div>'
            )

    html = (
        '<div class="architecture-container">'
        + "".join(nodes)
        + '</div>'
    )

    # Direct HTML rendering
    st.html(html)

    st.caption(
        "Simplified prediction architecture."
    )

    # ------------------------------------
    # Explainable AI branch
    # ------------------------------------

    st.subheader("Explainable AI Branch")

    with st.container(border=True):

        st.markdown(
            "**LightGBM → SHAP → Explanation**"
        )

        st.write(
            "SHAP explains the raw LightGBM model "
            "score when an explanation is requested. "
            "It is not required for every prediction."
        )

    st.divider()

    # ------------------------------------
    # Application components
    # ------------------------------------

    st.subheader("Application Components")

    components = pd.DataFrame([
        [
            "Frontend",
            "Streamlit",
            "User interface and visualization"
        ],
        [
            "Backend",
            "FastAPI",
            "REST API and request validation"
        ],
        [
            "Inference",
            "Python",
            "Data processing and model execution"
        ],
        [
            "Machine Learning",
            "LightGBM",
            "Risk classification"
        ],
        [
            "Calibration",
            "Sigmoid",
            "Probability calibration"
        ],
        [
            "Explainability",
            "SHAP",
            "Model interpretation"
        ],
        [
            "Model Storage",
            "Joblib",
            "Serialized inference artifacts"
        ]
    ], columns=[
        "Component",
        "Technology",
        "Responsibility"
    ])

    st.dataframe(
        components,
        hide_index=True,
        use_container_width=True
    )


# ========================================
# MACHINE LEARNING PIPELINE
# ========================================

def render_ml_pipeline():

    st.subheader("Machine Learning Workflow")

    pipeline = [
        (
            "01 — Data Loading",
            "Load electricity consumption records "
            "and binary target labels."
        ),
        (
            "02 — Exploratory Data Analysis",
            "Analyze class imbalance, missing values "
            "and consumption distributions."
        ),
        (
            "03 — Data Preprocessing",
            "Apply training-fitted missing-value "
            "handling and data validation."
        ),
        (
            "04 — Feature Engineering",
            "Extract statistical, temporal, seasonal, "
            "rolling and data-quality features."
        ),
        (
            "05 — Model Comparison",
            "Evaluate candidate machine learning "
            "classifiers using training data."
        ),
        (
            "06 — Model Optimization",
            "Optimize the selected model, handle "
            "class imbalance and calibrate probabilities."
        ),
        (
            "07 — Final Evaluation",
            "Evaluate the frozen model on an "
            "independent held-out test dataset."
        ),
        (
            "08 — Explainable AI",
            "Generate local and global SHAP explanations."
        ),
        (
            "09 — Production Inference",
            "Package preprocessing, feature extraction "
            "and the trained model for inference."
        ),
        (
            "10 — FastAPI Backend",
            "Expose production inference through "
            "validated REST API endpoints."
        ),
        (
            "11 — Frontend Dashboard",
            "Provide an interactive Streamlit dashboard "
            "for predictions, explainability and analytics."
        )
    ]

    # Compact workflow table
    pipeline_data = pd.DataFrame(
        pipeline,
        columns=[
            "Development Phase",
            "Description"
        ]
    )

    st.dataframe(
        pipeline_data,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Development Phase":
                st.column_config.TextColumn(
                    "Development Phase",
                    width="medium"
                ),

            "Description":
                st.column_config.TextColumn(
                    "Description",
                    width="large"
                )
        }
    )

    st.divider()

    # ------------------------------------
    # Final model configuration
    # ------------------------------------

    st.subheader("Final Model Configuration")

    configuration = pd.DataFrame([
        ["Classifier", "LightGBM"],
        ["Class Imbalance Strategy", "SMOTE"],
        ["SMOTE Sampling Ratio", "0.25"],
        ["Probability Calibration", "Sigmoid"],
        ["Engineered Features", "123"],
        ["Processed Features", "140"],
        ["Frozen Decision Threshold", "0.1174515834"],
        ["Minimum Observed Readings", "30"]
    ], columns=[
        "Configuration",
        "Value"
    ])

    st.dataframe(
        configuration,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Configuration of the Phase 6 frozen model "
        "used during Phase 7 evaluation."
    )

    st.divider()

    # ------------------------------------
    # Model performance highlights
    # ------------------------------------

    st.subheader("Held-out Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "ROC-AUC",
        "82.38%"
    )

    col2.metric(
        "Recall",
        "60.58%"
    )

    col3.metric(
        "Precision",
        "27.10%"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "F2 Score",
        "48.58%"
    )

    col5.metric(
        "Average Precision",
        "42.31%"
    )

    col6.metric(
        "Inspection Lift",
        "3.18x"
    )

    st.caption(
        "Historical Phase 7 results on 8,475 "
        "held-out consumers. These are not live "
        "performance measurements."
    )

    st.info(
        "Visit the Model Performance dashboard "
        "for detailed evaluation results."
    )


# ========================================
# TECHNOLOGY STACK
# ========================================

def render_technology_stack():

    st.subheader("Technology Stack")

    st.write(
        "GridGuard AI combines machine learning, "
        "backend development, data processing "
        "and interactive visualization technologies."
    )

    # Compact three-column technology cards
    for index in range(
        0,
        len(TECHNOLOGY_STACK),
        3
    ):

        columns = st.columns(3)

        technologies = TECHNOLOGY_STACK[
            index:index + 3
        ]

        for column, technology in zip(
            columns,
            technologies
        ):

            name, description = technology

            with column:

                html = f"""
                <div class="tech-card">

                    <div class="tech-name">
                        {escape(name)}
                    </div>

                    <div class="tech-description">
                        {escape(description)}
                    </div>

                </div>
                """

                # Direct HTML rendering
                st.html(html)

    st.divider()

    # ------------------------------------
    # Development practices
    # ------------------------------------

    st.subheader("Project Development Practices")

    st.markdown(
        dedent("""
        - Modular application architecture.
        - Reusable frontend components.
        - Centralized application configuration.
        - REST API request validation.
        - Automated backend testing.
        - Frozen model artifacts.
        - Reproducible evaluation reports.
        - Version-controlled source code.
        """).strip()
    )


# ========================================
# RESPONSIBLE AI
# ========================================

def render_responsible_ai():

    st.subheader(
        "Responsible AI and Model Limitations"
    )

    st.warning(DISCLAIMER)

    limitations = [
        (
            "Predictions Are Not Proof",
            "A flagged consumer is not confirmed "
            "to have committed electricity theft."
        ),
        (
            "False Positives",
            "Normal-labelled consumers may be "
            "incorrectly flagged for inspection."
        ),
        (
            "False Negatives",
            "Some positive-labelled consumers "
            "may not be identified by the model."
        ),
        (
            "Historical Dataset",
            "The model was trained using historical "
            "consumption data. Performance on current "
            "or different populations may vary."
        ),
        (
            "Missing Consumption Data",
            "Missing readings can influence "
            "model predictions and feature importance."
        ),
        (
            "Insufficient Data",
            "Consumers with fewer than 30 observed "
            "readings are not assigned a risk prediction "
            "by the production inference pipeline."
        ),
        (
            "Fixed Input Schema",
            "The current model requires the historical "
            "date schema used during training."
        ),
        (
            "Explainability Limitations",
            "SHAP explains model behavior, "
            "not causal relationships or evidence "
            "of wrongdoing."
        ),
        (
            "Human Verification",
            "Qualified human reviewers must verify "
            "screening results before any consequential "
            "action is taken."
        ),
        (
            "Privacy and Fairness",
            "Real consumer data requires appropriate "
            "authorization, privacy protection and "
            "fairness evaluation before operational use."
        )
    ]

    for title, description in limitations:

        with st.expander(title):

            st.write(description)

    st.divider()

    # ------------------------------------
    # Future improvements
    # ------------------------------------

    st.subheader("Future Improvements")

    st.markdown(
        dedent("""
        - Persistent prediction history.
        - Database integration.
        - Authentication and access control.
        - Improved application security.
        - Docker containerization.
        - Cloud deployment.
        - Model drift monitoring.
        - Evaluation on recent electricity datasets.
        - Support for newer consumption date ranges.
        - Additional fairness and reliability testing.
        """).strip()
    )

    st.info(
        "GridGuard AI is currently a research and "
        "decision-support application. Further "
        "validation is required before real-world "
        "utility deployment."
    )


# ========================================
# MAIN ABOUT PAGE
# ========================================

def render(is_healthy=None):

    # Compact page heading
    st.header("About GridGuard AI")

    st.caption(
        "Project information, architecture "
        "and development methodology."
    )

    # Compact horizontal banner
    render_hero()

    # Project statistics
    render_project_highlights()

    # Navigation tabs
    tabs = st.tabs([
        "Project Overview",
        "Architecture",
        "ML Pipeline",
        "Technology Stack",
        "Responsible AI"
    ])

    with tabs[0]:

        render_overview()

    with tabs[1]:

        render_architecture()

    with tabs[2]:

        render_ml_pipeline()

    with tabs[3]:

        render_technology_stack()

    with tabs[4]:

        render_responsible_ai()

    st.divider()

    st.caption(
        f"{APP_NAME} | Version {APP_VERSION} | "
        "Machine Learning and Explainable AI"
    )

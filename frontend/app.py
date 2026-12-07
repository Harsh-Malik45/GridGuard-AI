
import streamlit as st

from config import APP_NAME

from components.common import (
    load_css,
    render_footer
)

from components.sidebar import render_sidebar

from views import (
    home,
    single_prediction,
    bulk_prediction,
    explainability,
    model_performance,
    feature_importance,
    system_health,
    about
)


# ========================================
# APPLICATION CONFIGURATION
# ========================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ========================================
# LOAD GLOBAL STYLES
# ========================================

load_css()


# ========================================
# SIDEBAR
# ========================================

selected_page, is_healthy = render_sidebar()


# ========================================
# PAGE ROUTING
# ========================================

PAGES = {
    "Home": home.render,
    "Single Prediction": single_prediction.render,
    "Bulk Prediction": bulk_prediction.render,
    "Explainable AI": explainability.render,
    "Model Performance": model_performance.render,
    "Feature Importance": feature_importance.render,
    "System Health": system_health.render,
    "About": about.render
}


# ========================================
# RENDER SELECTED PAGE
# ========================================

page_renderer = PAGES.get(
    selected_page,
    home.render
)

page_renderer(is_healthy)


# ========================================
# APPLICATION FOOTER
# ========================================

render_footer()

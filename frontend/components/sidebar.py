
from html import escape

import streamlit as st

from config import (
    APP_NAME,
    APP_VERSION,
    APP_TAGLINE
)

from api_client import check_health


# ========================================
# NAVIGATION
# ========================================

NAVIGATION = {
    "Home": "🏠",
    "Single Prediction": "🔍",
    "Bulk Prediction": "📂",
    "Explainable AI": "🧠",
    "Model Performance": "📊",
    "Feature Importance": "📈",
    "System Health": "🖥️",
    "About": "ℹ️"
}


# ========================================
# BACKEND HEALTH CHECK
# ========================================

@st.cache_data(ttl=10, show_spinner=False)
def get_backend_health():

    return check_health()


# ========================================
# SIDEBAR BRANDING
# ========================================

def render_branding():

    st.html(f"""
        <div class="sidebar-brand">

            <div class="sidebar-brand-title">
                ⚡ {escape(APP_NAME)}
            </div>

            <div class="sidebar-brand-tagline">
                {escape(APP_TAGLINE)}
            </div>

        </div>
    """)


# ========================================
# SYSTEM STATUS
# ========================================

def render_system_status(is_healthy):

    if is_healthy:

        status_class = "sidebar-status-online"
        status_text = "System Online"

    else:

        status_class = "sidebar-status-offline"
        status_text = "System Unavailable"

    st.html(f"""
        <div class="sidebar-system-status {status_class}">

            <span class="sidebar-status-dot"></span>

            <span>{status_text}</span>

        </div>
    """)


# ========================================
# MAIN SIDEBAR
# ========================================

def render_sidebar():

    health = get_backend_health()

    is_healthy = (
        health.get("status") == "healthy"
        and health.get("model_loaded", False)
    )

    # Initialize or repair navigation state
    if (
        st.session_state.get("sidebar_navigation")
        not in NAVIGATION
    ):

        st.session_state["sidebar_navigation"] = "Home"

    with st.sidebar:

        render_branding()

        render_system_status(is_healthy)

        st.divider()

        st.caption("NAVIGATION")

        selected_page = st.radio(
            "Navigation",
            options=list(NAVIGATION.keys()),
            format_func=lambda page: (
                f"{NAVIGATION[page]}  {page}"
            ),
            label_visibility="collapsed",
            key="sidebar_navigation"
        )

        st.divider()

        st.html(f"""
            <div class="sidebar-footer">
                {escape(APP_NAME)} · v{escape(APP_VERSION)}
            </div>
        """)

    return selected_page, is_healthy

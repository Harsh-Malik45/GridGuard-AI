
from html import escape

import streamlit as st

from config import (
    CSS_PATH,
    DISCLAIMER
)


# ----------------------------------------
# Load custom CSS
# ----------------------------------------

def load_css():

    if CSS_PATH.exists():

        css = CSS_PATH.read_text(
            encoding="utf-8"
        )

        st.html(f"<style>{css}</style>")


# ----------------------------------------
# Balanced page header
# ----------------------------------------

def page_header(title, description=None):

    description_html = ""

    if description:

        description_html = (
            '<div class="page-description">'
            f'{escape(description)}'
            '</div>'
        )

    st.html(f"""
        <div class="page-header">

            <h1 class="page-title">
                {escape(title)}
            </h1>

            {description_html}

        </div>
    """)


# ----------------------------------------
# API error display
# ----------------------------------------

def show_api_error(error):

    st.error(str(error))

    st.caption(
        "Check the backend connection "
        "and try again."
    )


# ----------------------------------------
# Backend unavailable
# ----------------------------------------

def show_backend_unavailable():

    st.warning(
        "The FastAPI backend is unavailable."
    )

    st.caption(
        "Start the backend from the project root:"
    )

    st.code(
        "python -m uvicorn backend.main:app --reload",
        language="bash"
    )


# ----------------------------------------
# Application footer
# ----------------------------------------

def render_footer():

    st.html(f"""
        <div class="app-footer">

            <div>
                GridGuard AI | Explainable Machine Learning
            </div>

            <div class="footer-disclaimer">
                {escape(DISCLAIMER)}
            </div>

        </div>
    """)

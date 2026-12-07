
import streamlit as st

from config import DISCLAIMER


# ========================================
# NAVIGATION
# ========================================

def navigate_to(page):

    st.session_state["sidebar_navigation"] = page


# ========================================
# WELCOME BANNER
# ========================================

def render_welcome():

    st.header("Welcome to GridGuard AI")

    st.caption(
        "Intelligent Electricity Risk Screening"
    )

    st.html("""
        <div class="home-welcome">

            <div class="home-welcome-icon">
                ⚡
            </div>

            <div class="home-welcome-content">

                <div class="home-welcome-title">
                    Smarter Electricity Consumption Analysis
                </div>

                <div class="home-welcome-description">
                    Analyze electricity consumption patterns,
                    identify potential risks and understand
                    model predictions using explainable
                    machine learning.
                </div>

            </div>

        </div>
    """)


# ========================================
# GET STARTED
# ========================================

def render_quick_actions(is_healthy):

    st.subheader("Get Started")

    modules = [
        (
            "🔍",
            "Single Prediction",
            "Analyze individual consumer records "
            "and estimate electricity theft risk."
        ),
        (
            "📂",
            "Bulk Prediction",
            "Upload multiple consumer records "
            "for batch risk screening."
        ),
        (
            "🧠",
            "Explainable AI",
            "Understand individual model predictions "
            "using SHAP feature contributions."
        )
    ]

    columns = st.columns(3)

    for column, module in zip(columns, modules):

        icon, title, description = module

        with column:

            with st.container(border=True):

                st.html(f"""
                    <div class="home-action-icon">
                        {icon}
                    </div>

                    <div class="home-action-title">
                        {title}
                    </div>

                    <div class="home-action-description">
                        {description}
                    </div>
                """)

                st.button(
                    "Open Module →",
                    key=f"home_action_{title}",
                    use_container_width=True,
                    on_click=navigate_to,
                    args=(title,)
                )

    if not is_healthy:

        st.warning(
            "The prediction service is currently "
            "unavailable. Visit System Health "
            "to check the backend connection."
        )


# ========================================
# HOW IT WORKS
# ========================================

def render_workflow():

    st.subheader("How It Works")

    st.html("""
        <div class="home-workflow">

            <div class="home-workflow-step">
                <div class="home-step-number">01</div>
                <div class="home-step-icon">📤</div>
                <div class="home-step-title">
                    Upload Data
                </div>
                <div class="home-step-description">
                    Upload consumption CSV
                </div>
            </div>

            <div class="home-workflow-arrow">→</div>

            <div class="home-workflow-step">
                <div class="home-step-number">02</div>
                <div class="home-step-icon">⚙️</div>
                <div class="home-step-title">
                    Process Data
                </div>
                <div class="home-step-description">
                    Validate and extract features
                </div>
            </div>

            <div class="home-workflow-arrow">→</div>

            <div class="home-workflow-step">
                <div class="home-step-number">03</div>
                <div class="home-step-icon">🧠</div>
                <div class="home-step-title">
                    Estimate Risk
                </div>
                <div class="home-step-description">
                    Machine learning inference
                </div>
            </div>

            <div class="home-workflow-arrow">→</div>

            <div class="home-workflow-step">
                <div class="home-step-number">04</div>
                <div class="home-step-icon">📋</div>
                <div class="home-step-title">
                    Review Results
                </div>
                <div class="home-step-description">
                    Interpret screening results
                </div>
            </div>

        </div>
    """)


# ========================================
# EXPLORE PLATFORM
# ========================================

def render_platform_modules():

    st.subheader("Explore the Platform")

    modules = [
        (
            "📊",
            "Model Performance",
            "Explore historical evaluation metrics, "
            "calibration and inspection effectiveness."
        ),
        (
            "📈",
            "Feature Importance",
            "Understand global feature contributions "
            "and overall model behavior."
        ),
        (
            "🖥️",
            "System Health",
            "Check backend readiness, model availability "
            "and inference benchmarks."
        ),
        (
            "ℹ️",
            "About",
            "Explore project architecture, technology "
            "stack and development methodology."
        )
    ]

    for index in range(0, len(modules), 2):

        columns = st.columns(2)

        for column, module in zip(
            columns,
            modules[index:index + 2]
        ):

            icon, title, description = module

            with column:

                with st.container(border=True):

                    st.html(f"""
                        <div class="home-module">

                            <div class="home-module-icon">
                                {icon}
                            </div>

                            <div class="home-module-content">

                                <div class="home-module-title">
                                    {title}
                                </div>

                                <div class="home-module-description">
                                    {description}
                                </div>

                            </div>

                        </div>
                    """)

                    st.button(
                        "Explore →",
                        key=f"home_explore_{title}",
                        use_container_width=True,
                        on_click=navigate_to,
                        args=(title,)
                    )


# ========================================
# RESPONSIBLE AI
# ========================================

def render_responsible_ai():

    st.html("""
        <div class="home-responsible-heading">
            🛡️ Responsible AI
        </div>
    """)

    st.caption(DISCLAIMER)


# ========================================
# MAIN HOME PAGE
# ========================================

def render(is_healthy):

    render_welcome()

    render_quick_actions(is_healthy)

    render_workflow()

    render_platform_modules()

    render_responsible_ai()

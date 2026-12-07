import pandas as pd


# ----------------------------------------
# Feature display names
# ----------------------------------------

FEATURE_NAMES = {

    "longest_missing_gap":
        "Longest Missing Gap",

    "zero_count":
        "Zero Reading Count",

    "min_consumption":
        "Minimum Consumption",

    "spring_std":
        "Spring Consumption Variability",

    "longest_observed_zero_run":
        "Longest Observed Zero Run",

    "missing_count":
        "Missing Reading Count",

    "available_count":
        "Available Reading Count",

    "peak_to_average_ratio":
        "Peak-to-Average Ratio",

    "monthly_cv":
        "Monthly Coefficient of Variation",

    "autocorrelation_lag_30":
        "30-Day Autocorrelation",

    "autumn_std":
        "Autumn Consumption Variability"
}


# ----------------------------------------
# Format feature name
# ----------------------------------------

def format_feature_name(name):

    name = str(name)

    return FEATURE_NAMES.get(
        name,
        name.replace("_", " ").title()
    )


# ----------------------------------------
# Format probability
# ----------------------------------------

def format_probability(value):

    if value is None or pd.isna(value):

        return "N/A"

    return f"{float(value):.2%}"


# ----------------------------------------
# Format numeric value
# ----------------------------------------

def format_number(value, decimals=4):

    if value is None or pd.isna(value):

        return "N/A"

    return f"{float(value):,.{decimals}f}"


# ----------------------------------------
# SHAP direction
# ----------------------------------------

def shap_direction(value):

    if value > 0:

        return "Increases Raw Score"

    if value < 0:

        return "Decreases Raw Score"

    return "Neutral"
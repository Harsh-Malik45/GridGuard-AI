
import numpy as np
import pandas as pd

EPSILON = 1e-8


def safe_divide(numerator, denominator):

    denominator = denominator.where(
        denominator.abs() > EPSILON
    )

    return numerator.div(denominator)


def extract_statistical_features(data):

    features = pd.DataFrame(index=data.index)

    features["mean_consumption"] = data.mean(axis=1)

    features["median_consumption"] = data.median(axis=1)

    features["std_consumption"] = data.std(axis=1)

    features["variance_consumption"] = data.var(axis=1)

    features["min_consumption"] = data.min(axis=1)

    features["max_consumption"] = data.max(axis=1)

    features["total_consumption"] = data.sum(axis=1)

    features["consumption_range"] = (
        features["max_consumption"]
        - features["min_consumption"]
    )

    features["coefficient_of_variation"] = safe_divide(
        features["std_consumption"],
        features["mean_consumption"]
    )

    features["peak_to_average_ratio"] = safe_divide(
        features["max_consumption"],
        features["mean_consumption"]
    )

    features["rms_consumption"] = np.sqrt(
        data.pow(2).mean(axis=1)
    )

    features["mean_absolute_deviation"] = (
        data.sub(
            features["mean_consumption"],
            axis=0
        ).abs().mean(axis=1)
    )

    return features


def extract_distribution_features(data):

    features = pd.DataFrame(index=data.index)

    quantiles = data.quantile(
        [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
        axis=1
    ).T

    features["percentile_5"] = quantiles[0.05]

    features["percentile_10"] = quantiles[0.10]

    features["quartile_1"] = quantiles[0.25]

    features["quartile_3"] = quantiles[0.75]

    features["percentile_90"] = quantiles[0.90]

    features["percentile_95"] = quantiles[0.95]

    features["iqr"] = (
        quantiles[0.75] - quantiles[0.25]
    )

    features["percentile_range_90_10"] = (
        quantiles[0.90] - quantiles[0.10]
    )

    features["skewness"] = data.skew(axis=1)

    features["kurtosis"] = data.kurt(axis=1)

    return features


def calculate_autocorrelation(data, lag=1):

    if data.shape[1] <= lag:

        return pd.Series(
            np.nan,
            index=data.index
        )

    left = data.iloc[:, :-lag].copy()

    right = data.iloc[:, lag:].copy()

    right.columns = left.columns

    return left.corrwith(
        right,
        axis=1
    )


def calculate_trend(data):

    values = data.to_numpy(dtype=np.float64)

    time_index = np.arange(
        data.shape[1],
        dtype=np.float64
    )

    centered_time = (
        time_index - time_index.mean()
    )

    denominator = np.sum(
        centered_time ** 2
    )

    if denominator == 0:

        return pd.Series(
            np.nan,
            index=data.index
        )

    slopes = (
        values @ centered_time
    ) / denominator

    return pd.Series(
        slopes,
        index=data.index
    )


def extract_temporal_features(data):

    features = pd.DataFrame(index=data.index)

    daily_changes = data.diff(axis=1)

    features["mean_daily_change"] = (
        daily_changes.mean(axis=1)
    )

    features["std_daily_change"] = (
        daily_changes.std(axis=1)
    )

    features["mean_absolute_daily_change"] = (
        daily_changes.abs().mean(axis=1)
    )

    features["maximum_absolute_daily_change"] = (
        daily_changes.abs().max(axis=1)
    )

    features["consumption_trend"] = (
        calculate_trend(data)
    )

    features["autocorrelation_lag_1"] = (
        calculate_autocorrelation(data, lag=1)
    )

    features["autocorrelation_lag_7"] = (
        calculate_autocorrelation(data, lag=7)
    )

    features["autocorrelation_lag_30"] = (
        calculate_autocorrelation(data, lag=30)
    )

    features["first_30_days_mean"] = (
        data.iloc[:, :30].mean(axis=1)
    )

    features["last_30_days_mean"] = (
        data.iloc[:, -30:].mean(axis=1)
    )

    features["first_90_days_mean"] = (
        data.iloc[:, :90].mean(axis=1)
    )

    features["last_90_days_mean"] = (
        data.iloc[:, -90:].mean(axis=1)
    )

    features["first_last_30_difference"] = (
        features["last_30_days_mean"]
        - features["first_30_days_mean"]
    )

    features["first_last_90_difference"] = (
        features["last_90_days_mean"]
        - features["first_90_days_mean"]
    )

    return features


def extract_weekly_features(data):

    features = pd.DataFrame(index=data.index)

    weekdays = data.columns.dayofweek

    weekday_data = data.loc[:, weekdays < 5]

    weekend_data = data.loc[:, weekdays >= 5]

    features["weekday_mean"] = (
        weekday_data.mean(axis=1)
    )

    features["weekend_mean"] = (
        weekend_data.mean(axis=1)
    )

    features["weekday_std"] = (
        weekday_data.std(axis=1)
    )

    features["weekend_std"] = (
        weekend_data.std(axis=1)
    )

    features["weekend_weekday_ratio"] = safe_divide(
        features["weekend_mean"],
        features["weekday_mean"]
    )

    features["weekend_weekday_difference"] = (
        features["weekend_mean"]
        - features["weekday_mean"]
    )

    day_names = [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday"
    ]

    for day_number, day_name in enumerate(day_names):

        day_data = data.loc[
            :, weekdays == day_number
        ]

        features[f"{day_name}_mean"] = (
            day_data.mean(axis=1)
        )

    return features


def extract_monthly_features(data):

    features = pd.DataFrame(index=data.index)

    monthly_means = (
        data.T.groupby(
            data.columns.to_period("M")
        ).mean().T
    )

    features["monthly_mean"] = (
        monthly_means.mean(axis=1)
    )

    features["monthly_std"] = (
        monthly_means.std(axis=1)
    )

    features["monthly_min"] = (
        monthly_means.min(axis=1)
    )

    features["monthly_max"] = (
        monthly_means.max(axis=1)
    )

    features["monthly_range"] = (
        features["monthly_max"]
        - features["monthly_min"]
    )

    features["monthly_cv"] = safe_divide(
        features["monthly_std"],
        features["monthly_mean"]
    )

    features["monthly_mean_absolute_change"] = (
        monthly_means.diff(axis=1)
        .abs()
        .mean(axis=1)
    )

    features["monthly_max_absolute_change"] = (
        monthly_means.diff(axis=1)
        .abs()
        .max(axis=1)
    )

    for month in range(1, 13):

        month_data = data.loc[
            :, data.columns.month == month
        ]

        features[f"month_{month:02d}_mean"] = (
            month_data.mean(axis=1)
        )

    return features


def extract_seasonal_features(data):

    features = pd.DataFrame(index=data.index)

    seasons = {

        "winter": [12, 1, 2],

        "spring": [3, 4, 5],

        "summer": [6, 7, 8],

        "autumn": [9, 10, 11]

    }

    for season, months in seasons.items():

        season_data = data.loc[
            :, data.columns.month.isin(months)
        ]

        features[f"{season}_mean"] = (
            season_data.mean(axis=1)
        )

        features[f"{season}_std"] = (
            season_data.std(axis=1)
        )

    season_means = features[[
        "winter_mean",
        "spring_mean",
        "summer_mean",
        "autumn_mean"
    ]]

    features["seasonal_variation"] = (
        season_means.std(axis=1)
    )

    features["seasonal_range"] = (
        season_means.max(axis=1)
        - season_means.min(axis=1)
    )

    features["summer_winter_ratio"] = safe_divide(
        features["summer_mean"],
        features["winter_mean"]
    )

    return features


def extract_rolling_features(data):

    features = pd.DataFrame(index=data.index)

    for window in [7, 30, 90]:

        rolling = data.T.rolling(
            window=window,
            min_periods=window
        )

        rolling_mean = rolling.mean().T

        features[f"rolling_{window}_mean"] = (
            rolling_mean.mean(axis=1)
        )

        features[f"rolling_{window}_mean_std"] = (
            rolling_mean.std(axis=1)
        )

        features[f"rolling_{window}_mean_min"] = (
            rolling_mean.min(axis=1)
        )

        features[f"rolling_{window}_mean_max"] = (
            rolling_mean.max(axis=1)
        )

        features[f"rolling_{window}_mean_range"] = (
            rolling_mean.max(axis=1)
            - rolling_mean.min(axis=1)
        )

        del rolling_mean

        rolling_std = rolling.std().T

        features[f"rolling_{window}_average_std"] = (
            rolling_std.mean(axis=1)
        )

        features[f"rolling_{window}_maximum_std"] = (
            rolling_std.max(axis=1)
        )

        del rolling_std

    return features


def extract_anomaly_features(data):

    features = pd.DataFrame(index=data.index)

    quartiles = data.quantile(
        [0.25, 0.75],
        axis=1
    ).T

    q1 = quartiles[0.25]

    q3 = quartiles[0.75]

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr

    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (
        data.lt(lower_bound, axis=0)
        | data.gt(upper_bound, axis=0)
    )

    features["iqr_outlier_count"] = (
        outlier_mask.sum(axis=1)
    )

    features["iqr_outlier_percentage"] = (
        outlier_mask.mean(axis=1) * 100
    )

    del outlier_mask

    row_mean = data.mean(axis=1)

    row_std = data.std(axis=1).replace(
        0, np.nan
    )

    z_scores = (
        data.sub(row_mean, axis=0)
        .div(row_std, axis=0)
    )

    features["zscore_outlier_count"] = (
        z_scores.abs().gt(3).sum(axis=1)
    )

    features["maximum_absolute_zscore"] = (
        z_scores.abs().max(axis=1)
    )

    return features


def calculate_longest_run(boolean_data):

    values = boolean_data.to_numpy(dtype=bool)

    longest_runs = np.zeros(
        len(values),
        dtype=np.int32
    )

    current_runs = np.zeros(
        len(values),
        dtype=np.int32
    )

    for column in values.T:

        current_runs = np.where(
            column,
            current_runs + 1,
            0
        )

        longest_runs = np.maximum(
            longest_runs,
            current_runs
        )

    return pd.Series(
        longest_runs,
        index=boolean_data.index
    )


def extract_quality_features(
    data,
    missing_mask,
    indicators
):

    features = indicators.copy()

    observed_data = data.mask(missing_mask)

    features["observed_mean"] = (
        observed_data.mean(axis=1)
    )

    features["observed_median"] = (
        observed_data.median(axis=1)
    )

    features["observed_std"] = (
        observed_data.std(axis=1)
    )

    features["observed_min"] = (
        observed_data.min(axis=1)
    )

    features["observed_max"] = (
        observed_data.max(axis=1)
    )

    features["observed_total"] = (
        observed_data.sum(
            axis=1,
            min_count=1
        )
    )

    features["observed_cv"] = safe_divide(
        features["observed_std"],
        features["observed_mean"]
    )

    features["longest_missing_gap"] = (
        calculate_longest_run(missing_mask)
    )

    features["longest_observed_zero_run"] = (
        calculate_longest_run(
            observed_data.eq(0)
        )
    )

    features["observed_fraction"] = (
        observed_data.notna().mean(axis=1)
    )

    features["imputation_mean_difference"] = (
        data.mean(axis=1)
        - features["observed_mean"]
    )

    return features


def extract_all_features(
    data,
    missing_mask,
    indicators
):

    assert data.index.equals(missing_mask.index)

    assert data.index.equals(indicators.index)

    assert data.columns.equals(missing_mask.columns)

    assert isinstance(
        data.columns,
        pd.DatetimeIndex
    )

    assert data.columns.is_monotonic_increasing

    feature_groups = [

        extract_statistical_features(data),

        extract_distribution_features(data),

        extract_temporal_features(data),

        extract_weekly_features(data),

        extract_monthly_features(data),

        extract_seasonal_features(data),

        extract_rolling_features(data),

        extract_anomaly_features(data),

        extract_quality_features(
            data,
            missing_mask,
            indicators
        )

    ]

    features = pd.concat(
        feature_groups,
        axis=1
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    assert features.columns.is_unique

    assert features.index.equals(data.index)

    return features.astype("float32")


def extract_features_in_batches(
    data,
    missing_mask,
    indicators,
    batch_size=1000,
    verbose=True
):

    if batch_size <= 0:

        raise ValueError(
            "Batch size must be positive."
        )

    if len(data) == 0:

        raise ValueError(
            "Input dataset is empty."
        )

    batches = []

    total_rows = len(data)

    for start in range(
        0,
        total_rows,
        batch_size
    ):

        end = min(
            start + batch_size,
            total_rows
        )

        # Hybrid imputation can leave one block per consumption date.
        # Consolidate this batch before computing date-to-date differences.
        batch_data = data.iloc[start:end].copy()

        batch_mask = missing_mask.iloc[start:end]

        batch_indicators = indicators.iloc[start:end]

        batch_features = extract_all_features(
            batch_data,
            batch_mask,
            batch_indicators
        )

        batches.append(batch_features)

        if verbose:

            print(
                f"Processed {end}/{total_rows} consumers"
            )

    return pd.concat(
        batches,
        axis=0
    )

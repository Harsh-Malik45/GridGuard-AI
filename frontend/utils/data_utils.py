import csv
import io

import numpy as np
import pandas as pd


# ----------------------------------------
# Create downloadable CSV template
# ----------------------------------------

def create_single_template(required_dates):

    template = pd.DataFrame({
        "date": required_dates,
        "consumption": [None] * len(required_dates)
    })

    return template.to_csv(
        index=False
    ).encode("utf-8")


# ----------------------------------------
# Read single consumer CSV
# ----------------------------------------

def read_single_csv(file_content, required_dates):

    text = file_content.decode("utf-8-sig")

    reader = csv.reader(io.StringIO(text))

    header = next(reader, [])

    if not header:

        raise ValueError("The CSV file is empty.")

    if len(header) != len(set(header)):

        raise ValueError(
            "Duplicate CSV columns are not allowed."
        )

    data = pd.read_csv(
        io.StringIO(text),
        dtype=str,
        keep_default_na=False
    )

    required_dates = list(required_dates)

    # Long format
    if set(data.columns) == {"date", "consumption"}:

        data["date"] = data["date"].str.strip()

        if data["date"].duplicated().any():

            raise ValueError(
                "Duplicate dates are not allowed."
            )

        readings = data.set_index(
            "date"
        )["consumption"]

    # Wide format
    else:

        if len(data) != 1:

            raise ValueError(
                "Single prediction requires "
                "exactly one consumer."
            )

        readings = data.iloc[0].drop(
            labels=["consumer_id"],
            errors="ignore"
        )

    # Validate date schema
    missing_dates = set(required_dates) - set(
        readings.index
    )

    unexpected_dates = set(readings.index) - set(
        required_dates
    )

    if missing_dates or unexpected_dates:

        raise ValueError(
            f"Invalid date schema. "
            f"Missing dates: {len(missing_dates)}. "
            f"Unexpected dates: {len(unexpected_dates)}."
        )

    readings = readings.reindex(required_dates)

    readings = readings.replace(
        r"^\s*$",
        np.nan,
        regex=True
    )

    readings = pd.to_numeric(
        readings,
        errors="raise"
    )

    observed = readings.dropna()

    if not np.isfinite(observed).all():

        raise ValueError(
            "Infinite consumption values are not allowed."
        )

    if (observed < 0).any():

        raise ValueError(
            "Negative consumption is not allowed."
        )

    return readings.astype(float)


# ----------------------------------------
# Consumption quality statistics
# ----------------------------------------

def calculate_data_quality(readings):

    total = len(readings)

    available = int(
        readings.notna().sum()
    )

    missing = int(
        readings.isna().sum()
    )

    zero_count = int(
        readings.eq(0).sum()
    )

    return {
        "total_readings": total,
        "available_readings": available,
        "missing_readings": missing,
        "missing_percentage": (
            missing / total * 100
            if total else 0
        ),
        "zero_readings": zero_count,
        "zero_percentage": (
            zero_count / available * 100
            if available else 0
        )
    }


# ----------------------------------------
# Convert readings into API payload
# ----------------------------------------

def readings_to_payload(readings):

    return {
        str(date): (
            None
            if pd.isna(value)
            else float(value)
        )
        for date, value in readings.items()
    }


# ----------------------------------------
# Prepare chart dataframe
# ----------------------------------------

def prepare_consumption_dataframe(readings):

    return pd.DataFrame({
        "date": pd.to_datetime(readings.index),
        "consumption": readings.to_numpy()
    })



    # ----------------------------------------
# Create bulk CSV template
# ----------------------------------------

def create_bulk_template(required_dates):

    columns = [
        "consumer_id",
        *required_dates
    ]

    template = pd.DataFrame(
        columns=columns
    )

    return template.to_csv(
        index=False
    ).encode("utf-8")


# ----------------------------------------
# Validate bulk CSV
# ----------------------------------------

def validate_bulk_csv(
    file_content,
    required_dates,
    max_consumers=1000,
    max_upload_mb=20
):

    max_bytes = max_upload_mb * 1024 * 1024

    if len(file_content) > max_bytes:

        raise ValueError(
            "CSV exceeds the maximum upload size."
        )

    text = file_content.decode("utf-8-sig")

    reader = csv.reader(
        io.StringIO(text),
        strict=True
    )

    header = next(reader, [])

    if not header:

        raise ValueError("The CSV file is empty.")

    if len(header) != len(set(header)):

        raise ValueError(
            "Duplicate CSV columns are not allowed."
        )

    expected_columns = [
        "consumer_id",
        *required_dates
    ]

    if set(header) != set(expected_columns):

        raise ValueError(
            "CSV must contain consumer_id "
            "and all required consumption dates."
        )

    rows = []

    for row in reader:

        if not row:

            continue

        if len(row) != len(header):

            raise ValueError(
                "A CSV row contains an invalid "
                "number of columns."
            )

        rows.append(row)

        if len(rows) > max_consumers:

            raise ValueError(
                f"Maximum {max_consumers} "
                "consumers are allowed."
            )

    if not rows:

        raise ValueError(
            "No consumer records were found."
        )

    data = pd.DataFrame(
        rows,
        columns=header
    )

    data["consumer_id"] = (
        data["consumer_id"]
        .astype(str)
        .str.strip()
    )

    if data["consumer_id"].eq("").any():

        raise ValueError(
            "Consumer identifiers cannot be empty."
        )

    if data["consumer_id"].str.len().gt(100).any():

        raise ValueError(
            "Consumer identifiers must not "
            "exceed 100 characters."
        )

    if data["consumer_id"].duplicated().any():

        raise ValueError(
            "Duplicate consumer identifiers "
            "are not allowed."
        )

    readings = data[
        list(required_dates)
    ].replace(
        r"^\s*$",
        np.nan,
        regex=True
    )

    readings = readings.apply(
        pd.to_numeric,
        errors="raise"
    )

    values = readings.to_numpy(dtype=float)

    if np.isinf(values).any():

        raise ValueError(
            "Infinite readings are not allowed."
        )

    if (values < 0).any():

        raise ValueError(
            "Negative consumption is not allowed."
        )

    data = pd.concat(
        [
            data[["consumer_id"]],
            readings
        ],
        axis=1
    )

    return data


# ----------------------------------------
# Bulk dataset quality
# ----------------------------------------

def calculate_bulk_quality(
    data,
    minimum_observed=30
):

    readings = data.drop(
        columns=["consumer_id"]
    )

    available = readings.notna().sum(axis=1)

    missing = readings.isna().sum(axis=1)

    total_values = readings.size

    total_missing = int(missing.sum())

    return {

        "total_consumers": len(data),

        "readings_per_consumer": (
            readings.shape[1]
        ),

        "total_readings": total_values,

        "total_missing": total_missing,

        "missing_percentage": (
            total_missing / total_values * 100
            if total_values else 0
        ),

        "eligible_consumers": int(
            (available >= minimum_observed).sum()
        ),

        "insufficient_consumers": int(
            (available < minimum_observed).sum()
        )
    }


# ----------------------------------------
# Safe CSV export for spreadsheet programs
# ----------------------------------------

def export_prediction_csv(data):

    output = data.copy()

    def escape_cell(value):

        if isinstance(value, str):

            if value.lstrip().startswith(
                ("=", "+", "-", "@")
            ) or value.startswith(
                ("\t", "\r", "\n")
            ):

                return "'" + value

        return value

    for column in output.columns:

        output[column] = output[column].map(
            escape_cell
        )

    return output.to_csv(
        index=False
    ).encode("utf-8")
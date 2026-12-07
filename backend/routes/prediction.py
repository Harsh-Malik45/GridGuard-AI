import csv
import io
import logging

import pandas as pd

from fastapi import (
    APIRouter,
    HTTPException,
    UploadFile,
    File
)

from backend.schemas import (
    PredictionRequest,
    PredictionResponse,
    BulkPredictionResponse
)

from backend.config import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_SIZE_MB,
    MAX_BULK_CONSUMERS
)

from backend.services.inference_service import (
    run_single_prediction,
    run_bulk_prediction
)

from backend.services.concurrency import (
    inference_slot
)

from src.inference.validation import (
    get_expected_dates
)


logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Prediction"]
)


# ----------------------------------------
# Convert JSON request to DataFrame
# ----------------------------------------

def request_to_dataframe(request):

    expected_dates = (
        get_expected_dates()
        .strftime("%Y-%m-%d")
        .tolist()
    )

    if set(request.readings) != set(expected_dates):

        raise ValueError(
            "Reading dates do not match "
            "the required model date schema."
        )

    data = pd.DataFrame(
        [request.readings],
        index=[request.consumer_id]
    )

    data = data.reindex(
        columns=expected_dates
    )

    data.columns = pd.to_datetime(
        data.columns
    )

    return data.astype(float)


# ----------------------------------------
# Single consumer prediction
# ----------------------------------------

@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    try:

        data = request_to_dataframe(request)

        # Concurrency protection
        with inference_slot():

            return run_single_prediction(data)

    except HTTPException:

        raise

    except (ValueError, TypeError):

        raise HTTPException(
            status_code=422,
            detail="Invalid consumption input."
        )

    except Exception:

        logger.error(
            "Single prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed."
        )


# ----------------------------------------
# CSV processing
# ----------------------------------------

def parse_csv(content):

    text = content.decode("utf-8-sig")

    reader = csv.reader(
        io.StringIO(text)
    )

    header = next(reader, None)

    if not header:

        raise ValueError(
            "CSV file is empty."
        )

    if len(header) != len(set(header)):

        raise ValueError(
            "Duplicate CSV columns are not allowed."
        )

    if "consumer_id" not in header:

        raise ValueError(
            "CSV must contain a consumer_id column."
        )

    expected_dates = (
        get_expected_dates()
        .strftime("%Y-%m-%d")
        .tolist()
    )

    required_columns = {
        "consumer_id",
        *expected_dates
    }

    if set(header) != required_columns:

        raise ValueError(
            "CSV columns do not match "
            "the required input schema."
        )

    rows = []

    for row in reader:

        if not row:
            continue

        if len(row) != len(header):

            raise ValueError(
                "CSV contains an invalid row."
            )

        rows.append(row)

        if len(rows) > MAX_BULK_CONSUMERS:

            raise ValueError(
                f"Maximum {MAX_BULK_CONSUMERS} "
                "consumers allowed."
            )

    if not rows:

        raise ValueError(
            "CSV contains no consumer records."
        )

    data = pd.DataFrame(
        rows,
        columns=header
    )

    data["consumer_id"] = (
        data["consumer_id"].str.strip()
    )

    if (
        data["consumer_id"].eq("").any()
        or data["consumer_id"].str.len().gt(100).any()
    ):

        raise ValueError(
            "Invalid consumer identifiers."
        )

    if data["consumer_id"].duplicated().any():

        raise ValueError(
            "Duplicate consumer IDs are not allowed."
        )

    data = data.set_index("consumer_id")

    data = data[expected_dates]

    # Empty cells represent missing readings
    data = data.replace("", float("nan"))

    data = data.apply(
        pd.to_numeric,
        errors="raise"
    )

    data.columns = pd.to_datetime(
        data.columns
    )

    return data


# ----------------------------------------
# Bulk CSV prediction
# ----------------------------------------

@router.post(
    "/predict-bulk",
    response_model=BulkPredictionResponse
)
def predict_bulk(
    file: UploadFile = File(...)
):

    try:

        # Validate file extension
        if not (
            file.filename
            and file.filename.lower().endswith(".csv")
        ):

            raise HTTPException(
                status_code=415,
                detail="Only CSV files are supported."
            )

        # Enforce file size limit
        content = file.file.read(
            MAX_UPLOAD_BYTES + 1
        )

        if len(content) > MAX_UPLOAD_BYTES:

            raise HTTPException(
                status_code=413,
                detail=(
                    f"Maximum file size is "
                    f"{MAX_UPLOAD_SIZE_MB} MB."
                )
            )

        # Parse and validate CSV
        data = parse_csv(content)

        # Concurrency protection
        with inference_slot():

            return run_bulk_prediction(data)

    except HTTPException:

        raise

    except (
        ValueError,
        TypeError,
        UnicodeDecodeError,
        csv.Error
    ):

        raise HTTPException(
            status_code=422,
            detail=(
                "Invalid CSV content. "
                "Check the input schema and readings."
            )
        )

    except Exception:

        logger.error(
            "Bulk prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Bulk prediction failed."
        )

    finally:

        file.file.close()
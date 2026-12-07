import logging

import numpy as np
import pandas as pd

from fastapi import (
    APIRouter,
    HTTPException
)

from backend.schemas import (
    ExplanationRequest
)

from backend.routes.prediction import (
    request_to_dataframe
)

from backend.services.inference_service import (
    run_consumer_explanation
)

from backend.services.concurrency import (
    inference_slot
)


logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Explainable AI"]
)


# ----------------------------------------
# Convert SHAP results to JSON-safe values
# ----------------------------------------

def make_json_safe(value):

    if value is None or value is pd.NA:

        return None

    if isinstance(value, pd.DataFrame):

        return make_json_safe(
            value.to_dict(orient="records")
        )

    if isinstance(value, pd.Series):

        return make_json_safe(
            value.to_dict()
        )

    if isinstance(value, np.ndarray):

        return make_json_safe(
            value.tolist()
        )

    if isinstance(value, np.generic):

        return make_json_safe(
            value.item()
        )

    if isinstance(value, dict):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, float):

        if not np.isfinite(value):

            return None

    if isinstance(value, pd.Timestamp):

        return value.isoformat()

    return value


# ----------------------------------------
# Individual SHAP explanation
# ----------------------------------------

@router.post("/explain")
def explain(request: ExplanationRequest):

    try:

        # Convert request into DataFrame
        data = request_to_dataframe(request)

        # Concurrency protection
        with inference_slot():

            result = run_consumer_explanation(
                data=data,
                top_n=request.top_n
            )

        # Convert results to JSON-safe format
        return make_json_safe(result)

    except HTTPException:

        raise

    except (ValueError, TypeError):

        raise HTTPException(
            status_code=422,
            detail="Invalid consumption input."
        )

    except Exception:

        logger.error(
            "SHAP explanation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate explanation."
        )
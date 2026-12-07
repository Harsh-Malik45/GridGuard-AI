import logging

from fastapi import APIRouter, HTTPException

from backend.services.model_service import (
    fetch_model_information,
    fetch_input_schema,
    fetch_model_performance,
    fetch_feature_importance,
    fetch_benchmark_results
)

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Model Information"]
)

def execute_service(service):

    try:
        return service()

    except FileNotFoundError:

        logger.error(
            "Required model report is unavailable."
        )

        raise HTTPException(
            status_code=503,
            detail="Required model artifact unavailable."
        )

    except Exception:

        logger.exception(
            "Model information service failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve model information."
        )

@router.get("/model-info")
def model_information():

    return execute_service(
        fetch_model_information
    )

@router.get("/schema")
def input_schema():

    return execute_service(
        fetch_input_schema
    )

@router.get("/model-performance")
def model_performance():

    return execute_service(
        fetch_model_performance
    )

@router.get("/feature-importance")
def feature_importance():

    return execute_service(
        fetch_feature_importance
    )

@router.get("/benchmarks")
def benchmark_results():

    return execute_service(
        fetch_benchmark_results
    )
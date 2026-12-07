from fastapi import (
    APIRouter,
    Request,
    Response,
    status
)

from backend.config import (
    APP_NAME,
    APP_VERSION
)

from backend.schemas import HealthResponse

router = APIRouter(
    tags=["Health"]
)

@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check(
    request: Request,
    response: Response
):

    model_loaded = getattr(
        request.app.state,
        "model_loaded",
        False
    )

    if not model_loaded:

        response.status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
        )

    return {
        "status": (
            "healthy"
            if model_loaded
            else "unhealthy"
        ),
        "service": APP_NAME,
        "version": APP_VERSION,
        "model_loaded": model_loaded
    }
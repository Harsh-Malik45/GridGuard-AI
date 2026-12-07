import logging

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    Request
)

from fastapi.exceptions import (
    RequestValidationError
)

from fastapi.responses import (
    JSONResponse
)

from backend.config import (
    APP_NAME,
    APP_VERSION
)

from backend.routes import (
    health,
    model,
    prediction,
    explanation
)

from src.inference.model_loader import (
    load_model_bundle
)


# ----------------------------------------
# Logging configuration
# ----------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    )
)

logger = logging.getLogger(__name__)


# ----------------------------------------
# Application lifespan
# ----------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Starting GridGuard AI backend..."
    )

    app.state.model_loaded = False

    try:

        bundle = load_model_bundle()

        app.state.model_loaded = True

        logger.info(
            "Frozen inference bundle loaded successfully."
        )

        logger.info(
            "Model: %s",
            type(bundle["classifier"]).__name__
        )

        logger.info(
            "Decision threshold: %.12f",
            bundle["threshold"]
        )

        logger.info(
            "GridGuard AI backend is ready."
        )

    except Exception:

        logger.exception(
            "Model initialization failed."
        )

        raise

    try:

        yield

    finally:

        app.state.model_loaded = False

        logger.info(
            "GridGuard AI backend stopped."
        )


# ----------------------------------------
# FastAPI initialization
# ----------------------------------------

app = FastAPI(

    title=f"{APP_NAME} API",

    description=(
        "Explainable machine learning API for "
        "electricity theft risk screening and "
        "inspection prioritization."
    ),

    version=APP_VERSION,

    lifespan=lifespan,

    docs_url="/docs",

    redoc_url="/redoc"
)


# ----------------------------------------
# Global validation exception handler
# ----------------------------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):

    errors = []

    for error in exc.errors():

        # Avoid exposing user-supplied field names
        # and original input values.
        location = [
            item
            if isinstance(item, int)
            or item in (
                "body",
                "query",
                "path",
                "consumer_id",
                "readings",
                "top_n",
                "file"
            )
            else "<field>"
            for item in error["loc"]
        ]

        errors.append({
            "type": error["type"],
            "location": location,
            "message": "Invalid request value."
        })

    return JSONResponse(
        status_code=422,
        content={
            "detail": "Request validation failed.",
            "errors": errors
        }
    )


# ----------------------------------------
# Register API routes
# ----------------------------------------

app.include_router(health.router)

app.include_router(model.router)

app.include_router(prediction.router)

app.include_router(explanation.router)


# ----------------------------------------
# Root endpoint
# ----------------------------------------

@app.get("/", tags=["General"])
def root():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "documentation": "/docs",
        "health": "/health"
    }
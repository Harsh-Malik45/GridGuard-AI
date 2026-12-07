from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)

from backend.config import (
    REQUIRED_READINGS,
    DEFAULT_TOP_FEATURES,
    MAX_TOP_FEATURES
)


# ----------------------------------------
# Base schema
# ----------------------------------------

class BaseSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )


# ----------------------------------------
# Health response
# ----------------------------------------

class HealthResponse(BaseSchema):

    status: Literal["healthy", "unhealthy"]
    service: str
    version: str
    model_loaded: bool


# ----------------------------------------
# Single prediction request
# ----------------------------------------

class PredictionRequest(BaseSchema):

    consumer_id: str = Field(
        min_length=1,
        max_length=100,
        description="Unique consumer identifier"
    )

    readings: dict[str, float | None] = Field(
        description=(
            "Daily electricity consumption readings "
            "using YYYY-MM-DD date keys"
        )
    )

    @field_validator("consumer_id")
    @classmethod
    def validate_consumer_id(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Consumer ID cannot be empty."
            )

        return value

    @field_validator("readings")
    @classmethod
    def validate_readings(cls, readings):

        if len(readings) != REQUIRED_READINGS:
            raise ValueError(
                f"Exactly {REQUIRED_READINGS} "
                "daily readings are required."
            )

        for value in readings.values():

            if value is not None and value < 0:
                raise ValueError(
                    "Negative consumption is not allowed."
                )

        return readings


# ----------------------------------------
# Prediction response
# ----------------------------------------

class PredictionResponse(BaseSchema):

    consumer_id: str

    risk_probability: float | None = Field(
        ge=0,
        le=1
    )

    prediction: Literal[0, 1] | None

    decision_threshold: float = Field(
        ge=0,
        le=1
    )

    status: Literal[
        "Flagged for Inspection",
        "Not Flagged",
        "Insufficient Data"
    ]

    available_readings: int
    missing_readings: int
    missing_percentage: float
    disclaimer: str


# ----------------------------------------
# Bulk prediction response
# ----------------------------------------

class BulkSummary(BaseSchema):

    total_consumers: int
    flagged_consumers: int
    not_flagged_consumers: int
    insufficient_data_consumers: int


class BulkPredictionResponse(BaseSchema):

    summary: BulkSummary

    predictions: list[PredictionResponse]


# ----------------------------------------
# Explanation request
# ----------------------------------------

class ExplanationRequest(PredictionRequest):

    top_n: int = Field(
        default=DEFAULT_TOP_FEATURES,
        ge=1,
        le=MAX_TOP_FEATURES
    )
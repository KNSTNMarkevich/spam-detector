"""Shared request and response types for FastAPI and Streamlit."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        json_schema_extra={
            "examples": [{"text": "Получите посылку, срочно пришлите код из SMS."}]
        },
    )
    text: str = Field(
        min_length=1,
        max_length=5000,
        description="Текст сообщения на русском или английском языке.",
    )


class Indicator(BaseModel):
    name: str
    fragment: str


class Prediction(BaseModel):
    label: Literal["safe", "spam", "scam"]
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    uncertain: bool
    scenario: str | None = None
    indicators: list[Indicator] = Field(default_factory=list)
    model_version: str
    elapsed_ms: float = Field(ge=0)


class Health(BaseModel):
    ready: bool
    model_version: str | None = None


class Contribution(BaseModel):
    fragment: str
    weight: float


class Explanation(BaseModel):
    label: Literal["safe", "spam", "scam"]
    contributions: list[Contribution]
    elapsed_ms: float
    model_version: str


class ErrorResponse(BaseModel):
    """Public error response returned by the local API."""

    detail: str = Field(description="Причина отклонения запроса.")

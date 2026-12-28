
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)


class IntentPrediction(BaseModel):
    intent: str
    probability: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "message": "I want to cancel my purchase",
                "predicted_intent": "cancel_order",
                "probability": 0.905,
                "decision": "accepted",
                "requires_review": False,
                "threshold": 0.70,
                "similarity": 0.82,
                "ood_score": 0.73,
                "ood_threshold": 0.45,
                "top_predictions": [
                    {
                        "intent": "cancel_order",
                        "probability": 0.905
                    }
                ]
            }
        }
    )

    message: str
    predicted_intent: str
    probability: float = Field(ge=0, le=1)
    decision: Literal["accepted", "needs_review", "out_of_scope"]
    requires_review: bool
    threshold: float = Field(ge=0, le=1)
    similarity: float | None = Field(default=None, ge=-1, le=1)
    ood_score: float | None = Field(default=None, ge=-1, le=1)
    ood_threshold: float | None = Field(default=None, ge=-1, le=1)
    top_predictions: list[IntentPrediction]


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    embedding_model: str | None = None
    trained_at: str | None = None
    temperature: float | None = None
    acceptance_threshold: float
    ood_threshold: float | None = None
    metrics: dict[str, float] = {}


class ModelVersionSummary(BaseModel):
    version: str
    stage: Literal["candidate", "production", "archived"]
    metrics: dict[str, float]
    created_at: datetime
    active: bool


class ModelRegistryResponse(BaseModel):
    active_version: str
    active_stage: Literal["production", "loaded"]
    model_name: str
    versions: list[ModelVersionSummary]

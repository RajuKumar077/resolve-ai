
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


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
    decision: Literal["accepted", "needs_review"]
    requires_review: bool
    threshold: float = Field(ge=0, le=1)
    top_predictions: list[IntentPrediction]

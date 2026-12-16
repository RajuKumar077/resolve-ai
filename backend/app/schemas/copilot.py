from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.prediction import PredictionResponse


DraftStatus = Literal["drafted", "out_of_scope", "llm_disabled", "no_relevant_sources",
                      "insufficient_context", "uncited_draft", "llm_error", "skipped"]


class AssistRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    save: bool = True


class Source(BaseModel):
    id: int
    intent: str
    instruction: str
    response: str
    score: float


class Citation(Source):
    number: int


class AssistResponse(BaseModel):
    ticket_id: int | None = None
    prediction_id: int | None = None
    prediction: PredictionResponse
    draft: str | None
    draft_status: DraftStatus
    citations: list[Citation]
    invalid_citations: list[int] = []
    sources: list[Source]
    llm_model: str | None = None


class ReviewItem(BaseModel):
    prediction_id: int
    ticket_id: int
    message: str
    predicted_intent: str
    probability: float
    similarity: float | None
    margin: float
    decision: str
    top_predictions: list[dict]
    draft_reply: str | None
    created_at: datetime


class FeedbackRequest(BaseModel):
    prediction_id: int
    corrected_intent: str = Field(min_length=1, max_length=100)
    draft_action: Literal["approved", "edited", "rejected"] | None = None
    final_reply: str | None = Field(default=None, max_length=10000)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prediction_id: int
    corrected_intent: str
    intent_was_correct: bool
    draft_action: str | None
    created_at: datetime


class InsightsResponse(BaseModel):
    days: int
    total_predictions: int
    decisions: dict[str, int]
    automation_rate: float | None
    top_intents: list[dict]
    daily_volume: list[dict]
    reviewed: int
    reviewed_accuracy: float | None
    draft_actions: dict[str, int]

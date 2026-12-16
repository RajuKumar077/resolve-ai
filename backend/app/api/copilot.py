"""Phase 2-3 endpoints: copilot drafting, review queue, feedback, insights, admin."""

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.monitoring.metrics import DRAFTS, FEEDBACK, observe_prediction
from app.schemas.copilot import AssistRequest, AssistResponse, FeedbackRequest, FeedbackResponse, InsightsResponse, ReviewItem
from app.security.auth import require_api_key
from app.security.rate_limit import limiter
from app.services import ticket_service
from app.services.copilot_service import CopilotService, get_copilot_service
from app.services.intent_service import ModelNotAvailableError


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Copilot"], dependencies=[Depends(require_api_key)])


def copilot_dependency() -> CopilotService:
    try:
        return get_copilot_service()
    except ModelNotAvailableError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="The prediction model is not available. Train or restore the model artifacts.") from None


def _model_version(copilot: CopilotService) -> str:
    metadata = getattr(copilot.prediction_service.intent_service, "metadata", {})
    return metadata.get("trained_at") or metadata.get("model_name", "unknown")


def _save(db: Session, copilot: CopilotService, safe_message: str, result: dict) -> dict:
    row = ticket_service.record_ticket(db, safe_message, result, _model_version(copilot))
    return {"ticket_id": row.ticket_id, "prediction_id": row.id}


@router.post("/assist", response_model=AssistResponse)
@limiter.limit("30/minute")
def assist(request: Request, body: AssistRequest, copilot: CopilotService = Depends(copilot_dependency),
           db: Session = Depends(get_db)):
    """Classify, retrieve approved answers and draft a cited reply for an agent."""
    result = copilot.assist(body.message)
    observe_prediction(result["prediction"])
    DRAFTS.labels(result["draft_status"]).inc()
    ids = _save(db, copilot, result["prediction"]["message"], result) if body.save else {}
    return AssistResponse(**result, **ids)


@router.post("/assist/stream")
@limiter.limit("30/minute")
def assist_stream(request: Request, body: AssistRequest, copilot: CopilotService = Depends(copilot_dependency),
                  db: Session = Depends(get_db)):
    """Server-sent events: `prediction`, then `token` events, then `done` with the final AssistResponse."""

    def events():
        for event, data in copilot.stream(body.message):
            if event == "done":
                observe_prediction(data["prediction"])
                DRAFTS.labels(data["draft_status"]).inc()
                if body.save:
                    data = {**data, **_save(db, copilot, data["prediction"]["message"], data)}
            yield f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.get("/review-queue", response_model=list[ReviewItem])
def review_queue(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), db: Session = Depends(get_db)):
    """Tickets needing a human, least-confident first."""
    return ticket_service.review_queue(db, limit, offset)


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def feedback(body: FeedbackRequest, actor: str = Depends(require_api_key), db: Session = Depends(get_db)):
    """Agent confirms or corrects the intent and approves, edits or rejects the draft."""
    try:
        row = ticket_service.submit_feedback(db, body.prediction_id, actor, body.corrected_intent,
                                             body.draft_action, body.final_reply)
    except LookupError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from None
    FEEDBACK.labels(str(row.intent_was_correct).lower(), body.draft_action or "none").inc()
    return row


@router.get("/insights", response_model=InsightsResponse)
def insights(days: int = Query(7, ge=1, le=90), db: Session = Depends(get_db)):
    return ticket_service.insights(db, days)


@router.post("/admin/reload-model", tags=["Admin"])
def reload_model():
    """Reload model artifacts from disk after `retrain` promotes a new version."""
    from app.llm.factory import get_llm_client
    from app.services.intent_service import get_intent_service
    from app.services.prediction_service import get_prediction_service

    for cached in (get_intent_service, get_prediction_service, get_copilot_service, get_llm_client):
        cached.cache_clear()
    try:
        info = get_prediction_service().model_info()
    except ModelNotAvailableError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="No model artifacts found.") from None
    return {"status": "reloaded", "model": info}

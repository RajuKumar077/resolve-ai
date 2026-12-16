"""Phase 3: persist tickets/predictions/feedback, review queue, insights."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.db.models import AuditLog, Feedback, Prediction, Ticket


def _margin(top_predictions: list[dict]) -> float:
    probabilities = [p["probability"] for p in top_predictions]
    return round(probabilities[0] - (probabilities[1] if len(probabilities) > 1 else 0.0), 4)


def record_ticket(db: Session, message: str, result: dict, model_version: str) -> Prediction:
    """Store a ticket and its prediction (and draft, if the copilot produced one). Message must already be redacted."""
    prediction = result.get("prediction", result)
    ticket = Ticket(message=message)
    row = Prediction(
        ticket=ticket,
        model_version=model_version,
        predicted_intent=prediction["predicted_intent"],
        probability=prediction["probability"],
        similarity=prediction.get("similarity"),
        margin=_margin(prediction["top_predictions"]),
        decision=prediction["decision"],
        top_predictions=prediction["top_predictions"],
        draft_reply=result.get("draft"),
        citations=[c["id"] for c in result.get("citations", [])] or None,
    )
    db.add_all([ticket, row])
    db.commit()
    db.refresh(row)
    return row


def review_queue(db: Session, limit: int = 50, offset: int = 0) -> list[dict]:
    """Open tickets that need a human, least-confident first (smallest top-2 margin = most informative)."""
    reviewed = select(Feedback.prediction_id)
    query = (
        select(Prediction, Ticket)
        .join(Ticket)
        .where(Prediction.decision != "accepted", Ticket.status == "open", Prediction.id.not_in(reviewed))
        .order_by(Prediction.margin.asc(), Prediction.created_at.asc())
        .limit(limit)
        .offset(offset)
    )
    return [
        {
            "prediction_id": p.id, "ticket_id": t.id, "message": t.message, "predicted_intent": p.predicted_intent,
            "probability": p.probability, "similarity": p.similarity, "margin": p.margin, "decision": p.decision,
            "top_predictions": p.top_predictions, "draft_reply": p.draft_reply, "created_at": p.created_at,
        }
        for p, t in db.execute(query).all()
    ]


def submit_feedback(db: Session, prediction_id: int, agent_id: str, corrected_intent: str,
                    draft_action: str | None, final_reply: str | None) -> Feedback:
    prediction = db.get(Prediction, prediction_id)
    if prediction is None:
        raise LookupError(f"Prediction {prediction_id} not found")

    feedback = Feedback(
        prediction_id=prediction_id, agent_id=agent_id, corrected_intent=corrected_intent,
        intent_was_correct=corrected_intent == prediction.predicted_intent,
        draft_action=draft_action, final_reply=final_reply,
    )
    prediction.ticket.status = "resolved"
    db.add_all([feedback, AuditLog(actor=agent_id, action="feedback", entity="prediction", entity_id=prediction_id,
                                   details={"corrected_intent": corrected_intent, "draft_action": draft_action})])
    db.commit()
    db.refresh(feedback)
    return feedback


def insights(db: Session, days: int = 7) -> dict:
    since = datetime.now(UTC) - timedelta(days=days)
    recent = Prediction.created_at >= since

    decisions = dict(db.execute(select(Prediction.decision, func.count()).where(recent).group_by(Prediction.decision)).all())
    intents = db.execute(
        select(Prediction.predicted_intent, func.count()).where(recent)
        .group_by(Prediction.predicted_intent).order_by(func.count().desc()).limit(10)
    ).all()
    daily = db.execute(
        select(func.date(Prediction.created_at), func.count()).where(recent)
        .group_by(func.date(Prediction.created_at)).order_by(func.date(Prediction.created_at))
    ).all()
    feedback_total, feedback_correct = db.execute(
        select(func.count(), func.sum(case((Feedback.intent_was_correct, 1), else_=0)))
        .where(Feedback.created_at >= since)
    ).one()
    drafts = dict(db.execute(
        select(Feedback.draft_action, func.count()).where(Feedback.created_at >= since, Feedback.draft_action.is_not(None))
        .group_by(Feedback.draft_action)
    ).all())

    total = sum(decisions.values())
    return {
        "days": days,
        "total_predictions": total,
        "decisions": decisions,
        "automation_rate": round(decisions.get("accepted", 0) / total, 4) if total else None,
        "top_intents": [{"intent": i, "count": c} for i, c in intents],
        "daily_volume": [{"date": str(d), "count": c} for d, c in daily],
        "reviewed": feedback_total or 0,
        "reviewed_accuracy": round((feedback_correct or 0) / feedback_total, 4) if feedback_total else None,
        "draft_actions": drafts,
    }


def labelled_feedback(db: Session) -> list[tuple[str, str]]:
    """(message, corrected_intent) pairs for retraining, excluding out-of-scope corrections."""
    rows = db.execute(
        select(Ticket.message, Feedback.corrected_intent)
        .join(Prediction, Prediction.ticket_id == Ticket.id)
        .join(Feedback, Feedback.prediction_id == Prediction.id)
        .where(Feedback.corrected_intent != "out_of_scope")
    ).all()
    return [(message, intent) for message, intent in rows]

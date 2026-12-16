"""Prometheus metrics. HTTP metrics come from prometheus-fastapi-instrumentator; these are domain metrics."""

from prometheus_client import Counter, Histogram


PREDICTIONS = Counter("resolveai_predictions_total", "Predictions by decision and intent", ["decision", "intent"])
CONFIDENCE = Histogram("resolveai_prediction_confidence", "Calibrated top-1 probability",
                       buckets=(0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
SIMILARITY = Histogram("resolveai_ood_similarity", "Nearest-centroid similarity",
                       buckets=(0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
DRAFTS = Counter("resolveai_drafts_total", "Copilot draft outcomes", ["status"])
FEEDBACK = Counter("resolveai_feedback_total", "Agent feedback", ["intent_was_correct", "draft_action"])


def observe_prediction(prediction: dict) -> None:
    PREDICTIONS.labels(prediction["decision"], prediction["predicted_intent"]).inc()
    CONFIDENCE.observe(prediction["probability"])
    if prediction.get("similarity") is not None:
        SIMILARITY.observe(prediction["similarity"])


def instrument(app) -> None:
    from prometheus_fastapi_instrumentator import Instrumentator

    Instrumentator(excluded_handlers=["/metrics", "/health"]).instrument(app).expose(app, include_in_schema=False)

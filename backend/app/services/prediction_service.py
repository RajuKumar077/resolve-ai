from functools import lru_cache

from app.core.config import DEFAULT_ACCEPTANCE_THRESHOLD, Settings, get_settings
from app.services.decision_engine import DecisionEngine
from app.services.intent_service import IntentService, get_intent_service


def resolve_thresholds(settings: Settings, metadata: dict) -> tuple[float, float | None]:
    """Environment overrides win; otherwise use thresholds tuned at training time."""
    tuned = metadata.get("thresholds", {})
    acceptance = settings.decision_threshold
    if acceptance is None:
        acceptance = tuned.get("acceptance", DEFAULT_ACCEPTANCE_THRESHOLD)
    ood = settings.ood_threshold if settings.ood_threshold is not None else tuned.get("out_of_scope")
    return acceptance, ood


class PredictionService:
    def __init__(self, intent_service: IntentService, decision_engine: DecisionEngine, top_k: int = 3):
        self.intent_service = intent_service
        self.decision_engine = decision_engine
        self.top_k = top_k

    def predict(self, message: str):
        intent_result = self.intent_service.predict(message, top_k=self.top_k)
        decision_result = self.decision_engine.evaluate(intent_result)

        return {
            "message": intent_result["message"],
            **decision_result,
            "top_predictions": intent_result["predictions"],
        }

    def model_info(self) -> dict:
        metadata = getattr(self.intent_service, "metadata", {})
        return {
            "model_name": metadata.get("model_name", "unknown"),
            "embedding_model": metadata.get("embedding_model"),
            "trained_at": metadata.get("trained_at"),
            "temperature": metadata.get("temperature"),
            "acceptance_threshold": self.decision_engine.threshold,
            "ood_threshold": self.decision_engine.ood_threshold,
            "metrics": metadata.get("metrics", {}),
        }


@lru_cache
def get_prediction_service() -> PredictionService:
    settings = get_settings()
    intent_service = get_intent_service()
    acceptance, ood = resolve_thresholds(settings, intent_service.metadata)
    return PredictionService(
        intent_service=intent_service,
        decision_engine=DecisionEngine(acceptance, ood),
        top_k=settings.top_k,
    )

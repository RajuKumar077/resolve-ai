import os
import tempfile


# Isolate tests from local state before any app module reads settings.
os.environ.setdefault("RESOLVEAI_DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/test.db")
os.environ.setdefault("RESOLVEAI_RATE_LIMIT_ENABLED", "false")
os.environ.setdefault("RESOLVEAI_API_KEYS", "")
os.environ.setdefault("RESOLVEAI_LLM_PROVIDER", "none")

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.services.decision_engine import DecisionEngine
from app.services.intent_service import REQUIRED_FILES
from app.services.prediction_service import PredictionService


class StubIntentService:
    """Deterministic stand-in for the ML model so API tests run without artifacts."""

    metadata = {"model_name": "stub", "embedding_model": "stub-embeddings", "temperature": 1.0, "metrics": {"validation_accuracy": 0.99}}

    # message -> (ranked intents, nearest-centroid similarity)
    responses = {
        "I want to cancel my purchase": ([("cancel_order", 0.905), ("delete_account", 0.04), ("check_cancellation_fee", 0.009)], 0.82),
        "Where is my order?": ([("track_order", 0.55), ("delivery_period", 0.30), ("cancel_order", 0.05)], 0.74),
        "What is my mortgage interest rate?": ([("payment_issue", 0.41), ("get_refund", 0.22), ("check_invoice", 0.10)], 0.21),
    }
    default = ([("get_invoice", 0.81), ("check_invoice", 0.12), ("track_order", 0.02)], 0.77)

    def predict(self, message: str, top_k: int = 3):
        if not message.strip():
            raise ValueError("Message cannot be empty.")
        ranked, similarity = self.responses.get(message.strip(), self.default)
        predictions = [{"intent": i, "probability": p} for i, p in ranked[:top_k]]
        return {
            "message": message.strip(),
            "predicted_intent": predictions[0]["intent"],
            "predictions": predictions,
            "similarity": similarity,
        }


@pytest.fixture
def stub_prediction_service():
    return PredictionService(StubIntentService(), DecisionEngine(0.70, ood_threshold=0.45))


@pytest.fixture
def client(stub_prediction_service, monkeypatch):
    monkeypatch.setenv("RESOLVEAI_PRELOAD_MODEL", "false")
    get_settings.cache_clear()

    from app.api.prediction import prediction_service_dependency
    from app.main import app

    app.dependency_overrides[prediction_service_dependency] = lambda: stub_prediction_service
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    get_settings.cache_clear()


def model_artifacts_available() -> bool:
    model_dir = get_settings().model_dir
    return all((model_dir / name).exists() for name in REQUIRED_FILES)


requires_model = pytest.mark.skipif(
    not model_artifacts_available(),
    reason="Model artifacts not found; run app.experiments.classification.train_hybrid",
)

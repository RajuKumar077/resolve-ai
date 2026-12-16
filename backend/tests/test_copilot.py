"""Phase 2-4 unit tests with stubs (no LLM, no Postgres, no trained model)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.llm.base import LLMError
from app.llm.prompts import extract_citations
from app.monitoring.drift import categorical_psi, psi
from app.rag.retriever import InMemoryRetriever, KnowledgeItem
from app.security.pii import redact
from app.services.copilot_service import CopilotService
from app.services.decision_engine import DecisionEngine
from app.services.prediction_service import PredictionService
from tests.conftest import StubIntentService


class StubLLM:
    model = "stub-llm"

    def __init__(self, reply="Sorry about that. You can cancel from your account page [1].", fail=False):
        self.reply, self.fail = reply, fail

    def generate(self, system, user):
        if self.fail:
            raise LLMError("down")
        return self.reply

    def stream(self, system, user):
        if self.fail:
            raise LLMError("down")
        yield from self.reply.split(" ")


def make_retriever():
    items = [KnowledgeItem(0, "cancel_order", "cancel my order", "Go to Orders > Cancel."),
             KnowledgeItem(1, "get_invoice", "send invoice", "Invoices are under Billing.")]
    return InMemoryRetriever(items, np.eye(2))


def make_copilot(llm=None, retriever="default"):
    prediction = PredictionService(StubIntentService(), DecisionEngine(0.70, 0.45))
    return CopilotService(prediction, make_retriever() if retriever == "default" else retriever, llm,
                          embed_fn=lambda texts: np.array([[1.0, 0.0]] * len(texts)), min_retrieval_score=0.3)


def test_pii_redaction():
    text = redact("Email me at jane.doe@example.com or call +44 7700 900123, card 4111 1111 1111 1111")

    assert "jane.doe" not in text and "4111" not in text and "7700" not in text
    assert "[EMAIL]" in text and "[CARD]" in text and "[PHONE]" in text


def test_citation_extraction():
    assert extract_citations("See [1] and [3], also [1].", num_sources=2) == ([1], [3])


def test_placeholder_secrets_are_treated_as_unset():
    settings = Settings(api_keys="__REPLACE_ME__, real-key", llm_api_key="__REPLACE_WITH_KEY__")

    assert settings.api_key_list == ["real-key"]
    assert settings.llm_api_key_value is None


def test_retriever_filters_by_intent():
    results = make_retriever().search(np.array([1.0, 0.0]), "get_invoice", top_k=2)

    assert [r["intent"] for r in results] == ["get_invoice"]


def test_copilot_drafts_with_citations():
    result = make_copilot(StubLLM()).assist("I want to cancel my purchase")

    assert result["draft_status"] == "drafted"
    assert result["citations"][0]["number"] == 1


@pytest.mark.parametrize(
    ("message", "llm", "expected"),
    [
        ("What is my mortgage interest rate?", StubLLM(), "out_of_scope"),
        ("I want to cancel my purchase", None, "llm_disabled"),
        ("I want to cancel my purchase", StubLLM(fail=True), "llm_error"),
        ("I want to cancel my purchase", StubLLM("INSUFFICIENT_CONTEXT"), "insufficient_context"),
        ("I want to cancel my purchase", StubLLM("No citation here."), "uncited_draft"),
    ],
)
def test_copilot_guardrails(message, llm, expected):
    assert make_copilot(llm).assist(message)["draft_status"] == expected


def test_copilot_stream_events():
    events = [event for event, _ in make_copilot(StubLLM()).stream("I want to cancel my purchase")]

    assert events[0] == "prediction" and events[-1] == "done" and "token" in events


def test_psi_detects_shift():
    assert psi(np.array([50, 50.]), np.array([50, 50.])) == pytest.approx(0.0)
    assert psi(np.array([90, 10.]), np.array([10, 90.])) > 0.25
    assert categorical_psi({"a": 10}, {"a": 10}) == pytest.approx(0.0)


@pytest.fixture
def copilot_client(monkeypatch):
    from app.api.copilot import copilot_dependency
    from app.main import app

    app.dependency_overrides[copilot_dependency] = lambda: make_copilot(StubLLM())
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_assist_review_feedback_insights_flow(copilot_client):
    assisted = copilot_client.post("/api/v1/assist", json={"message": "Where is my order?"}).json()
    assert assisted["prediction"]["decision"] == "needs_review"

    queue = copilot_client.get("/api/v1/review-queue").json()
    assert any(item["prediction_id"] == assisted["prediction_id"] for item in queue)

    feedback = copilot_client.post("/api/v1/feedback", json={
        "prediction_id": assisted["prediction_id"], "corrected_intent": "track_order", "draft_action": "approved"})
    assert feedback.status_code == 201 and feedback.json()["intent_was_correct"] is True

    queue_after = copilot_client.get("/api/v1/review-queue").json()
    assert all(item["prediction_id"] != assisted["prediction_id"] for item in queue_after)

    insights = copilot_client.get("/api/v1/insights").json()
    assert insights["total_predictions"] >= 1 and insights["reviewed"] >= 1


def test_feedback_unknown_prediction_returns_404(copilot_client):
    response = copilot_client.post("/api/v1/feedback", json={"prediction_id": 999999, "corrected_intent": "x"})

    assert response.status_code == 404


def test_api_key_required_when_configured(copilot_client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("RESOLVEAI_API_KEYS", "secret-key")
    get_settings.cache_clear()
    try:
        assert copilot_client.get("/api/v1/insights").status_code == 401
        assert copilot_client.get("/api/v1/insights", headers={"X-API-Key": "secret-key"}).status_code == 200
    finally:
        monkeypatch.delenv("RESOLVEAI_API_KEYS")
        get_settings.cache_clear()

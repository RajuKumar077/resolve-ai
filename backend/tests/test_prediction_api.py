from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert set(response.json()) == {"status", "model_loaded"}


def test_valid_prediction(client):
    response = client.post("/api/v1/predict", json={"message": "I want to cancel my purchase"})

    assert response.status_code == 200

    data = response.json()
    assert data["message"] == "I want to cancel my purchase"
    assert data["predicted_intent"] == "cancel_order"
    assert data["decision"] == "accepted"
    assert data["requires_review"] is False
    assert data["probability"] >= data["threshold"]


def test_uncertain_prediction_requires_review(client):
    response = client.post("/api/v1/predict", json={"message": "Where is my order?"})

    assert response.status_code == 200

    data = response.json()
    assert data["decision"] == "needs_review"
    assert data["requires_review"] is True
    assert data["probability"] < data["threshold"]


def test_unrelated_message_is_out_of_scope(client):
    response = client.post("/api/v1/predict", json={"message": "What is my mortgage interest rate?"})

    assert response.status_code == 200

    data = response.json()
    assert data["decision"] == "out_of_scope"
    assert data["requires_review"] is True
    assert data["similarity"] < data["ood_threshold"]


def test_model_info(client):
    response = client.get("/api/v1/model")

    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "stub"
    assert data["acceptance_threshold"] == 0.70
    assert data["ood_threshold"] == 0.45


@pytest.mark.parametrize("payload", [{"message": ""}, {}, {"message": "x" * 5001}])
def test_invalid_payload_returns_422(client, payload):
    assert client.post("/api/v1/predict", json=payload).status_code == 422


def test_prediction_response_structure(client):
    response = client.post("/api/v1/predict", json={"message": "I need my invoice"})

    assert response.status_code == 200

    data = response.json()
    assert {
        "message", "predicted_intent", "probability", "decision",
        "requires_review", "threshold", "top_predictions",
    } <= data.keys()
    assert isinstance(data["top_predictions"], list)


def test_invalid_prediction_returns_400(client, stub_prediction_service):
    with patch.object(stub_prediction_service, "predict", side_effect=ValueError("Invalid prediction input")):
        response = client.post("/api/v1/predict", json={"message": "I want to cancel my purchase"})

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid prediction input"


def test_internal_error_details_are_hidden(client, stub_prediction_service):
    with patch.object(stub_prediction_service, "predict", side_effect=RuntimeError("Secret internal system information")):
        response = client.post("/api/v1/predict", json={"message": "I want to cancel my purchase"})

    assert response.status_code == 500
    assert "Secret internal system information" not in response.text
    assert response.json()["detail"] == "An internal error occurred while processing the prediction."


def test_missing_model_returns_503(monkeypatch, tmp_path):
    from app.core.config import get_settings
    from app.main import app
    from app.services.intent_service import get_intent_service
    from app.services.prediction_service import get_prediction_service

    monkeypatch.setenv("RESOLVEAI_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("RESOLVEAI_PRELOAD_MODEL", "false")
    for cached in (get_settings, get_intent_service, get_prediction_service):
        cached.cache_clear()

    try:
        with TestClient(app) as test_client:
            response = test_client.post("/api/v1/predict", json={"message": "I want to cancel my purchase"})
            health = test_client.get("/health").json()

        assert response.status_code == 503
        assert health == {"status": "degraded", "model_loaded": False}
    finally:
        for cached in (get_settings, get_intent_service, get_prediction_service):
            cached.cache_clear()

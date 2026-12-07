
from fastapi.testclient import TestClient
from unittest.mock import patch
from app.main import app


client = TestClient(app)


def test_valid_prediction():
    response = client.post(
        "/api/v1/predict",
        json={"message": "I want to cancel my purchase"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "I want to cancel my purchase"
    assert data["predicted_intent"] == "cancel_order"
    assert data["decision"] == "accepted"
    assert data["requires_review"] is False
    assert data["probability"] >= data["threshold"]


def test_uncertain_prediction_requires_review():
    response = client.post(
        "/api/v1/predict",
        json={"message": "Where is my order?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["decision"] == "needs_review"
    assert data["requires_review"] is True
    assert data["probability"] < data["threshold"]


def test_empty_message():
    response = client.post(
        "/api/v1/predict",
        json={"message": ""}
    )

    assert response.status_code == 422


def test_missing_message():
    response = client.post(
        "/api/v1/predict",
        json={}
    )

    assert response.status_code == 422


def test_prediction_response_structure():
    response = client.post(
        "/api/v1/predict",
        json={"message": "I need my invoice"}
    )

    assert response.status_code == 200

    data = response.json()

    required_fields = {
        "message",
        "predicted_intent",
        "probability",
        "decision",
        "requires_review",
        "threshold",
        "top_predictions"
    }

    assert required_fields.issubset(data.keys())
    assert isinstance(data["top_predictions"], list)


def test_invalid_prediction_returns_400():
    with patch(
        "app.api.prediction.prediction_service.predict",
        side_effect=ValueError("Invalid prediction input")
    ):
        response = client.post(
            "/api/v1/predict",
            json={"message": "I want to cancel my purchase"}
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid prediction input"


def test_unexpected_error_returns_500():
    with patch(
        "app.api.prediction.prediction_service.predict",
        side_effect=RuntimeError("Database connection failed")
    ):
        response = client.post(
            "/api/v1/predict",
            json={"message": "I want to cancel my purchase"}
        )

    assert response.status_code == 500


def test_internal_error_details_are_hidden():
    with patch(
        "app.api.prediction.prediction_service.predict",
        side_effect=RuntimeError("Secret internal system information")
    ):
        response = client.post(
            "/api/v1/predict",
            json={"message": "I want to cancel my purchase"}
        )

    assert response.status_code == 500
    assert "Secret internal system information" not in response.text
    assert response.json()["detail"] == (
        "An internal error occurred while processing the prediction."
    )

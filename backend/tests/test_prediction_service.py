import pytest

from tests.conftest import requires_model


def test_service_combines_intent_and_decision(stub_prediction_service):
    result = stub_prediction_service.predict("I want to cancel my purchase")

    assert result["predicted_intent"] == "cancel_order"
    assert result["decision"] == "accepted"
    assert result["top_predictions"][0]["intent"] == "cancel_order"


def test_service_routes_low_confidence_to_review(stub_prediction_service):
    result = stub_prediction_service.predict("Where is my order?")

    assert result["decision"] == "needs_review"
    assert result["requires_review"] is True


def test_service_rejects_blank_message(stub_prediction_service):
    with pytest.raises(ValueError):
        stub_prediction_service.predict("   ")


@requires_model
@pytest.mark.parametrize(
    ("message", "expected_intent"),
    [
        ("I want to cancel my purchase", "cancel_order"),
        ("Please send me my invoice", "get_invoice"),
        ("I want to change my delivery address", "change_shipping_address"),
    ],
)
def test_real_model_predicts_clear_intents(message, expected_intent):
    from app.services.prediction_service import get_prediction_service

    result = get_prediction_service().predict(message)

    assert result["predicted_intent"] == expected_intent
    probabilities = [p["probability"] for p in result["top_predictions"]]
    assert probabilities == sorted(probabilities, reverse=True)

import pytest
from pydantic import ValidationError

from app.schemas.prediction import PredictionRequest, PredictionResponse


VALID_RESPONSE = {
    "message": "I want to cancel my purchase",
    "predicted_intent": "cancel_order",
    "probability": 0.905,
    "decision": "accepted",
    "requires_review": False,
    "threshold": 0.70,
    "top_predictions": [
        {"intent": "cancel_order", "probability": 0.905},
        {"intent": "delete_account", "probability": 0.0416},
        {"intent": "check_cancellation_fee", "probability": 0.009},
    ],
}


def test_valid_response_parses():
    result = PredictionResponse(**VALID_RESPONSE)

    assert result.predicted_intent == "cancel_order"
    assert len(result.top_predictions) == 3


@pytest.mark.parametrize(
    ("field", "value"),
    [("probability", 1.5), ("probability", -0.1), ("decision", "maybe"), ("threshold", 2.0), ("similarity", 1.5), ("ood_score", -1.5)],
)
def test_invalid_response_values_rejected(field, value):
    with pytest.raises(ValidationError):
        PredictionResponse(**{**VALID_RESPONSE, field: value})


def test_out_of_scope_decision_accepted_by_schema():
    overrides = {"decision": "out_of_scope", "requires_review": True, "similarity": 0.2, "ood_threshold": 0.45}
    result = PredictionResponse(**{**VALID_RESPONSE, **overrides})

    assert result.decision == "out_of_scope"


@pytest.mark.parametrize("message", ["", "x" * 5001])
def test_request_length_limits(message):
    with pytest.raises(ValidationError):
        PredictionRequest(message=message)

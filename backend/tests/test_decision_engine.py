import pytest

from app.core.config import Settings
from app.services.decision_engine import DecisionEngine
from app.services.prediction_service import resolve_thresholds


def make_prediction(intent: str, probability: float, similarity: float | None = None) -> dict:
    return {"predictions": [{"intent": intent, "probability": probability}], "similarity": similarity}


@pytest.mark.parametrize(
    ("probability", "expected_decision"),
    [(0.905, "accepted"), (0.70, "accepted"), (0.65, "needs_review"), (0.42, "needs_review")],
)
def test_threshold_routing(probability, expected_decision):
    result = DecisionEngine(0.70).evaluate(make_prediction("cancel_order", probability))

    assert result["decision"] == expected_decision
    assert result["requires_review"] is (expected_decision == "needs_review")
    assert result["predicted_intent"] == "cancel_order"
    assert result["threshold"] == 0.70


def test_custom_threshold():
    result = DecisionEngine(0.95).evaluate(make_prediction("cancel_order", 0.905))

    assert result["decision"] == "needs_review"


def test_ood_score_overrides_raw_centroid_similarity_for_routing():
    engine = DecisionEngine(0.70, ood_threshold=0.5)
    prediction = {
        **make_prediction("cancel_order", 0.99, similarity=0.2),
        "ood_score": 0.8,
    }

    result = engine.evaluate(prediction)

    assert result["decision"] == "accepted"
    assert result["similarity"] == 0.2
    assert result["ood_score"] == 0.8


@pytest.mark.parametrize(
    ("probability", "similarity", "expected_decision"),
    [
        (0.99, 0.20, "out_of_scope"),   # confident but unlike any known intent
        (0.40, 0.20, "out_of_scope"),
        (0.99, 0.80, "accepted"),
        (0.50, 0.80, "needs_review"),
        (0.99, 0.45, "accepted"),       # boundary: equal to threshold is in scope
    ],
)
def test_out_of_scope_routing(probability, similarity, expected_decision):
    result = DecisionEngine(0.70, ood_threshold=0.45).evaluate(make_prediction("cancel_order", probability, similarity))

    assert result["decision"] == expected_decision
    assert result["requires_review"] is (expected_decision != "accepted")


def test_out_of_scope_disabled_without_threshold_or_similarity():
    assert DecisionEngine(0.70).evaluate(make_prediction("x", 0.9, 0.1))["decision"] == "accepted"
    assert DecisionEngine(0.70, 0.45).evaluate(make_prediction("x", 0.9, None))["decision"] == "accepted"


@pytest.mark.parametrize(("threshold", "ood"), [(-0.1, None), (1.1, None), (0.7, 1.5), (0.7, -1.5)])
def test_invalid_thresholds_rejected(threshold, ood):
    with pytest.raises(ValueError):
        DecisionEngine(threshold, ood)


def test_resolve_thresholds_prefers_environment_then_metadata():
    metadata = {"thresholds": {"acceptance": 0.83, "out_of_scope": 0.41}}

    assert resolve_thresholds(Settings(), metadata) == (0.83, 0.41)
    assert resolve_thresholds(Settings(decision_threshold=0.9, ood_threshold=0.3), metadata) == (0.9, 0.3)
    assert resolve_thresholds(Settings(), {}) == (0.70, None)

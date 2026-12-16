import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from app.ml.calibration import calibrated_proba, classifier_logits, expected_calibration_error, fit_temperature
from app.ml.ood import compute_centroids, confidence_adjusted_similarity, max_similarity
from app.ml.thresholds import risk_coverage_table, select_acceptance_threshold, select_ood_score, select_ood_threshold


def test_logits_reproduce_predict_proba():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    y = np.repeat(["a", "b", "c"], 40)
    X[y == "b"] += 2
    X[y == "c"] -= 2
    model = LogisticRegression(max_iter=500).fit(X, y)

    assert np.allclose(calibrated_proba(classifier_logits(model, X)), model.predict_proba(X), atol=1e-6)


def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 3, size=600)
    logits = rng.normal(size=(600, 3))
    logits[np.arange(600), labels] += 1.0
    logits *= 8  # overconfident

    temperature = fit_temperature(logits, labels)
    correct = logits.argmax(axis=1) == labels

    assert temperature > 1
    ece_raw = expected_calibration_error(calibrated_proba(logits).max(axis=1), correct)
    ece_cal = expected_calibration_error(calibrated_proba(logits, temperature).max(axis=1), correct)
    assert ece_cal < ece_raw


def test_ece_zero_when_confidence_matches_accuracy():
    confidences = np.full(100, 0.8)
    correct = np.array([True] * 80 + [False] * 20)

    assert expected_calibration_error(confidences, correct) == pytest.approx(0.0)


def test_centroid_similarity_separates_in_and_out_of_scope():
    train = np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0.1, 0.9, 0]], dtype=float)
    train /= np.linalg.norm(train, axis=1, keepdims=True)
    labels = np.array(["a", "a", "b", "b"])
    centroids = compute_centroids(train, labels, np.array(["a", "b"]))

    sims = max_similarity(np.array([[1.0, 0, 0], [0, 0, 1.0]]), centroids)

    assert np.allclose(np.linalg.norm(centroids, axis=1), 1)
    assert sims[0] > 0.9 and sims[1] < 0.1


def test_acceptance_threshold_is_lowest_meeting_target():
    confidences = np.array([0.95, 0.92, 0.90, 0.85, 0.80, 0.60, 0.55])
    correct = np.array([True, True, True, True, False, False, True])

    result = select_acceptance_threshold(confidences, correct, target_precision=0.97)

    assert result["target_met"] is True
    assert result["threshold"] == pytest.approx(0.81)
    assert result["precision"] == 1.0
    assert result["coverage"] == pytest.approx(4 / 7)


def test_acceptance_threshold_reports_unreachable_target():
    result = select_acceptance_threshold(np.array([0.9, 0.9]), np.array([True, False]), target_precision=0.97)

    assert result["target_met"] is False
    assert result["precision"] == 0.5


def test_ood_threshold_respects_false_reject_budget():
    similarity = np.linspace(0, 1, 101)

    threshold = select_ood_threshold(similarity, max_false_reject=0.05)

    assert (similarity < threshold).mean() <= 0.05


def test_confidence_adjusted_similarity_penalizes_uncertain_predictions():
    similarity = np.array([0.6, 0.6])
    confidence = np.array([0.99, 0.5])

    scores = confidence_adjusted_similarity(similarity, confidence, weight=4)

    assert scores[0] > scores[1]
    assert np.all((-1 <= scores) & (scores <= 1))


def test_ood_score_selection_uses_validation_targets_and_calibration_margin():
    in_similarity = np.array([0.55, 0.56, 0.57, 0.58, 0.59] * 20)
    in_confidence = np.full(100, 0.99)
    oos_similarity = np.array([0.52, 0.53, 0.54, 0.55, 0.56] * 20)
    oos_confidence = np.full(100, 0.5)

    result = select_ood_score(
        in_similarity,
        in_confidence,
        oos_similarity,
        oos_confidence,
        max_false_reject=0.10,
        min_ood_reject=0.90,
        calibration_margin=0.01,
        confidence_weights=(0.0, 1.0),
    )

    assert result["confidence_weight"] == 1.0
    assert result["validation_false_reject_rate"] <= 0.09
    assert result["validation_ood_reject_rate"] >= 0.90
    assert result["target_met"] is True


def test_risk_coverage_table_shape():
    rows = risk_coverage_table(np.array([0.9, 0.6]), np.array([True, False]), thresholds=(0.5, 0.8, 0.99))

    assert rows[0] == {"threshold": 0.5, "precision": 0.5, "coverage": 1.0}
    assert rows[1] == {"threshold": 0.8, "precision": 1.0, "coverage": 0.5}
    assert rows[2]["precision"] is None

"""Probability calibration via temperature scaling."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def classifier_logits(classifier, features) -> np.ndarray:
    """Pre-softmax scores. For multiclass LogisticRegression, softmax(logits) == predict_proba."""
    scores = classifier.decision_function(features)
    if scores.ndim == 1:  # binary: predict_proba == softmax([0, z])
        scores = np.column_stack([np.zeros_like(scores), scores])
    return scores


def calibrated_proba(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return softmax(logits / temperature, axis=1)


def fit_temperature(logits: np.ndarray, label_indices: np.ndarray) -> float:
    """Single scalar T that minimizes negative log-likelihood on held-out data."""
    rows = np.arange(len(label_indices))

    def nll(log_t: float) -> float:
        return -log_softmax(logits / np.exp(log_t), axis=1)[rows, label_indices].mean()

    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(result.x))


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Weighted average gap between confidence and accuracy across equal-width bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidences > low) & (confidences <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidences[in_bin].mean())
    return float(ece)

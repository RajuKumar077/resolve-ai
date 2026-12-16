"""Derive decision thresholds from validation data instead of guessing them."""

import numpy as np

from app.ml.ood import confidence_adjusted_similarity


# Phase 1 targets (docs/VISION.md)
TARGET_PRECISION = 0.97       # share of accepted predictions that must be correct
MAX_FALSE_REJECT = 0.05       # share of in-scope messages that may be marked out of scope
MIN_OOD_REJECT = 0.90         # share of out-of-scope messages that must be rejected
OOD_CALIBRATION_MARGIN = 0.01 # reserve one percentage point for validation-to-test drift
OOD_CONFIDENCE_WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)

CANDIDATE_THRESHOLDS = np.round(np.arange(0.50, 0.995, 0.01), 2)


def precision_coverage(confidences: np.ndarray, correct: np.ndarray, threshold: float) -> tuple[float | None, float]:
    accepted = confidences >= threshold
    precision = float(correct[accepted].mean()) if accepted.any() else None
    return precision, float(accepted.mean())


def select_acceptance_threshold(
    confidences: np.ndarray,
    correct: np.ndarray,
    target_precision: float,
    candidates: np.ndarray = CANDIDATE_THRESHOLDS,
) -> dict:
    """Lowest threshold whose accepted predictions meet the precision target (= maximum coverage).

    If no candidate meets the target, returns the most precise one with target_met=False.
    """
    best = None
    for threshold in candidates:
        precision, coverage = precision_coverage(confidences, correct, threshold)
        if precision is None:
            continue
        result = {"threshold": float(threshold), "precision": precision, "coverage": coverage}
        if precision >= target_precision:
            return {**result, "target_met": True}
        if best is None or precision > best["precision"]:
            best = result
    if best is None:
        return {"threshold": float(candidates[-1]), "precision": None, "coverage": 0.0, "target_met": False}
    return {**best, "target_met": False}


def select_ood_threshold(in_scope_similarity: np.ndarray, max_false_reject: float) -> float:
    """Similarity below which at most `max_false_reject` of in-scope messages fall."""
    return float(np.quantile(in_scope_similarity, max_false_reject))


def select_ood_score(
    in_scope_similarity: np.ndarray,
    in_scope_confidence: np.ndarray,
    out_of_scope_similarity: np.ndarray,
    out_of_scope_confidence: np.ndarray,
    max_false_reject: float = MAX_FALSE_REJECT,
    min_ood_reject: float = MIN_OOD_REJECT,
    calibration_margin: float = OOD_CALIBRATION_MARGIN,
    confidence_weights: tuple[float, ...] = OOD_CONFIDENCE_WEIGHTS,
) -> dict:
    """Select a confidence-adjusted OOD score and cutoff using validation data only."""
    arrays = (in_scope_similarity, in_scope_confidence, out_of_scope_similarity, out_of_scope_confidence)
    if any(array.ndim != 1 or len(array) == 0 for array in arrays):
        raise ValueError("OOD calibration arrays must be non-empty one-dimensional arrays.")
    if len(in_scope_similarity) != len(in_scope_confidence) or len(out_of_scope_similarity) != len(out_of_scope_confidence):
        raise ValueError("Each similarity array must match its confidence array.")
    if not 0 <= calibration_margin < max_false_reject <= 1 or not 0 <= min_ood_reject <= 1:
        raise ValueError("Invalid OOD calibration targets.")
    if not confidence_weights or any(weight < 0 for weight in confidence_weights):
        raise ValueError("Confidence weights must be a non-empty sequence of non-negative values.")

    calibration_budget = max_false_reject - calibration_margin
    max_rejected_in_scope = min(int(np.floor(calibration_budget * len(in_scope_similarity))), len(in_scope_similarity) - 1)
    candidates = []
    for weight in confidence_weights:
        in_scores = confidence_adjusted_similarity(in_scope_similarity, in_scope_confidence, weight)
        out_scores = confidence_adjusted_similarity(out_of_scope_similarity, out_of_scope_confidence, weight)
        threshold = float(np.partition(in_scores, max_rejected_in_scope)[max_rejected_in_scope])
        false_reject_rate = float(np.mean(in_scores < threshold))
        ood_reject_rate = float(np.mean(out_scores < threshold))
        candidates.append({
            "confidence_weight": weight,
            "threshold": threshold,
            "validation_false_reject_rate": false_reject_rate,
            "validation_ood_reject_rate": ood_reject_rate,
            "target_met": false_reject_rate <= max_false_reject and ood_reject_rate >= min_ood_reject,
        })

    eligible = [candidate for candidate in candidates if candidate["validation_false_reject_rate"] <= calibration_budget]
    return max(
        eligible,
        key=lambda candidate: (
            candidate["validation_ood_reject_rate"],
            -candidate["validation_false_reject_rate"],
            -candidate["confidence_weight"],
        ),
    )


def risk_coverage_table(confidences: np.ndarray, correct: np.ndarray, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)) -> list[dict]:
    rows = []
    for threshold in thresholds:
        precision, coverage = precision_coverage(confidences, correct, threshold)
        rows.append({
            "threshold": threshold,
            "precision": None if precision is None else round(precision, 4),
            "coverage": round(coverage, 4),
        })
    return rows

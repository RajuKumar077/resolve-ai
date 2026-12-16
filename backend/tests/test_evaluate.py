import numpy as np
import pandas as pd

from app.experiments.evaluate import render_model_card, run_evaluation
from app.services.decision_engine import DecisionEngine


class FakeScorer:
    """Scores by keyword: in-scope words give a confident prediction and high similarity."""

    classes = np.array(["cancel_order", "get_invoice"])
    metadata = {"model_name": "fake", "embedding_model": "fake-emb", "temperature": 1.0,
                "trained_at": "2026-01-01", "classes": ["cancel_order", "get_invoice"], "train_size": 10}

    def score(self, texts):
        probabilities, similarity = [], []
        for text in texts:
            if "cancel" in text:
                probabilities.append([0.99, 0.01])
                similarity.append(0.9)
            elif "invoice" in text:
                probabilities.append([0.02, 0.98])
                similarity.append(0.85)
            else:
                probabilities.append([0.6, 0.4])
                similarity.append(0.1)
        return np.array(probabilities), np.array(similarity)


def make_report(prediction_fn=None):
    in_scope = pd.DataFrame({"instruction": ["cancel it", "cancel order", "send invoice", "invoice please"],
                             "intent": ["cancel_order", "cancel_order", "get_invoice", "get_invoice"]})
    out_of_scope = pd.DataFrame({"text": ["mortgage rate", "card stolen", "exchange rate"]})
    handwritten = pd.DataFrame({"text": ["pls cancel", "weather today", "foo"],
                                "intent": ["cancel_order", "out_of_scope", "not_a_real_intent"]})
    return run_evaluation(FakeScorer(), DecisionEngine(0.9, ood_threshold=0.5), in_scope, out_of_scope, handwritten, prediction_fn)


def test_report_metrics_and_targets():
    report = make_report(prediction_fn=lambda message: None)

    assert report["in_scope_test"]["accuracy"] == 1.0
    assert report["in_scope_test"]["accepted_precision"] == 1.0
    assert report["in_scope_test"]["false_reject_rate"] == 0.0
    assert report["out_of_scope_test"]["reject_rate"] == 1.0
    assert report["out_of_scope_test"]["similarity_auroc"] == 1.0
    assert report["handwritten"]["unknown_labels"] == ["not_a_real_intent"]
    assert report["handwritten"]["out_of_scope_reject_rate"] == 1.0
    assert report["all_targets_met"] is True


def test_missing_latency_fails_target():
    report = make_report(prediction_fn=None)

    assert report["targets"]["p95_latency_ms"]["met"] is False
    assert report["all_targets_met"] is False


def test_model_card_renders():
    report = make_report(prediction_fn=lambda message: None)

    card = render_model_card(report, FakeScorer.metadata)

    assert card.startswith("# Model Card: fake")
    assert "| Accepted predictions that are correct | ≥ 97.0% | 100.0% | ✅ |" in card

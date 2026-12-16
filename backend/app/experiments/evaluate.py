"""Evaluate the trained model against the Phase 1 targets and write a report and model card.

Datasets:
  in-scope      data/processed/bitext_test.csv         (held out, never used for training or tuning)
  out-of-scope  data/processed/banking77_test.csv      (realistic support messages from another domain)
  hand-written  backend/eval/handwritten.csv           (realistic phrasing; label "out_of_scope" = should be rejected)

Outputs:
  backend/app/models/saved/eval_report.json
  docs/MODEL_CARD.md

Run from backend/:
    python -m app.experiments.evaluate            # report only
    python -m app.experiments.evaluate --strict   # exit 1 if any target is missed (for CI)
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from app.core.config import BACKEND_DIR, PROJECT_ROOT, get_settings
from app.ml.calibration import expected_calibration_error
from app.ml.thresholds import MAX_FALSE_REJECT, MIN_OOD_REJECT, TARGET_PRECISION, risk_coverage_table
from app.monitoring.drift import BINS as DRIFT_BINS
from app.services.decision_engine import DecisionEngine


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("evaluate")

OUT_OF_SCOPE_LABEL = "out_of_scope"
HANDWRITTEN_PATH = BACKEND_DIR / "eval" / "handwritten.csv"
MODEL_CARD_PATH = Path(os.environ.get("RESOLVEAI_MODEL_CARD_PATH", PROJECT_ROOT / "docs" / "MODEL_CARD.md"))
MAX_P95_LATENCY_MS = 200.0


def decide(
    engine: DecisionEngine,
    probabilities: np.ndarray,
    similarity: np.ndarray | None,
    ood_score: np.ndarray | None = None,
) -> np.ndarray:
    top = probabilities.max(axis=1)
    sims = similarity if similarity is not None else [None] * len(top)
    scores = ood_score if ood_score is not None else [None] * len(top)
    decisions = []
    for probability, similarity_value, score in zip(top, sims, scores, strict=True):
        prediction = {
            "predictions": [{"intent": "", "probability": float(probability)}],
            "similarity": None if similarity_value is None else float(similarity_value),
        }
        if score is not None:
            prediction["ood_score"] = float(score)
        decisions.append(engine.evaluate(prediction)["decision"])
    return np.array(decisions)


def calculate_ood_scores(service, probabilities: np.ndarray, similarity: np.ndarray | None) -> np.ndarray | None:
    scorer = getattr(service, "ood_scores", None)
    return scorer(probabilities, similarity) if scorer is not None else similarity


def rate(mask: np.ndarray) -> float | None:
    return round(float(mask.mean()), 4) if len(mask) else None


def evaluate_in_scope(service, engine, texts, labels) -> dict:
    probabilities, similarity = service.score(texts)
    ood_score = calculate_ood_scores(service, probabilities, similarity)
    predicted = service.classes[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    correct = predicted == labels
    decisions = decide(engine, probabilities, similarity, ood_score)
    accepted = decisions == "accepted"

    return {
        "size": len(texts),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "macro_f1": round(float(f1_score(labels, predicted, average="macro")), 4),
        "ece": round(expected_calibration_error(confidence, correct), 4),
        "accepted_precision": round(float(correct[accepted].mean()), 4) if accepted.any() else None,
        "coverage": rate(accepted),
        "false_reject_rate": rate(decisions == "out_of_scope"),
        "decisions": pd.Series(decisions).value_counts().to_dict(),
        "risk_coverage": risk_coverage_table(confidence, correct),
        "_similarity": similarity,
        "_ood_score": ood_score,
        "_baseline": {
            "confidence_histogram": np.histogram(confidence, bins=DRIFT_BINS)[0].tolist(),
            "intent_distribution": pd.Series(predicted).value_counts().to_dict(),
        },
    }


def evaluate_out_of_scope(service, engine, texts) -> dict:
    probabilities, similarity = service.score(texts)
    ood_score = calculate_ood_scores(service, probabilities, similarity)
    decisions = decide(engine, probabilities, similarity, ood_score)
    return {
        "size": len(texts),
        "reject_rate": rate(decisions == "out_of_scope"),
        "wrongly_accepted_rate": rate(decisions == "accepted"),
        "decisions": pd.Series(decisions).value_counts().to_dict(),
        "_similarity": similarity,
        "_ood_score": ood_score,
    }


def evaluate_handwritten(service, engine, frame: pd.DataFrame) -> dict:
    known = set(service.classes) | {OUT_OF_SCOPE_LABEL}
    unknown_labels = sorted(set(frame["intent"]) - known)
    frame = frame[frame["intent"].isin(known)]

    in_scope = frame[frame["intent"] != OUT_OF_SCOPE_LABEL]
    oos = frame[frame["intent"] == OUT_OF_SCOPE_LABEL]
    in_result = evaluate_in_scope(service, engine, in_scope["text"].tolist(), in_scope["intent"].to_numpy()) if len(in_scope) else {}
    oos_result = evaluate_out_of_scope(service, engine, oos["text"].tolist()) if len(oos) else {}
    in_result.pop("_baseline", None)

    return {
        "in_scope_size": len(in_scope),
        "out_of_scope_size": len(oos),
        "accuracy": in_result.get("accuracy"),
        "accepted_precision": in_result.get("accepted_precision"),
        "coverage": in_result.get("coverage"),
        "false_reject_rate": in_result.get("false_reject_rate"),
        "out_of_scope_reject_rate": oos_result.get("reject_rate"),
        "unknown_labels": unknown_labels,
    }


def measure_latency(prediction_fn, messages: list[str], warmup: int = 5) -> dict:
    for message in messages[:warmup]:
        prediction_fn(message)
    timings = []
    for message in messages:
        start = time.perf_counter()
        prediction_fn(message)
        timings.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": round(float(np.percentile(timings, 50)), 1), "p95_ms": round(float(np.percentile(timings, 95)), 1)}


def check_targets(report: dict) -> dict:
    test, oos, latency = report["in_scope_test"], report["out_of_scope_test"], report.get("latency", {})

    def check(value, target, higher_is_better=True):
        if value is None:
            return {"value": None, "target": target, "met": False}
        return {"value": value, "target": target, "met": value >= target if higher_is_better else value <= target}

    return {
        "accepted_precision": check(test["accepted_precision"], TARGET_PRECISION),
        "out_of_scope_reject_rate": check(oos.get("reject_rate"), MIN_OOD_REJECT),
        "false_reject_rate": check(test["false_reject_rate"], MAX_FALSE_REJECT, higher_is_better=False),
        "p95_latency_ms": check(latency.get("p95_ms"), MAX_P95_LATENCY_MS, higher_is_better=False),
    }


def run_evaluation(service, engine, in_scope: pd.DataFrame, out_of_scope: pd.DataFrame | None,
                   handwritten: pd.DataFrame | None, prediction_fn=None) -> dict:
    test = evaluate_in_scope(service, engine, in_scope["instruction"].astype(str).tolist(), in_scope["intent"].astype(str).to_numpy())
    oos = evaluate_out_of_scope(service, engine, out_of_scope["text"].astype(str).tolist()) if out_of_scope is not None else {}

    in_sim, oos_sim = test.pop("_similarity"), oos.pop("_similarity", None)
    in_ood_score, oos_ood_score = test.pop("_ood_score", in_sim), oos.pop("_ood_score", oos_sim)
    baseline = test.pop("_baseline")
    if in_sim is not None and oos_sim is not None:
        y = np.r_[np.ones(len(in_sim)), np.zeros(len(oos_sim))]
        oos["similarity_auroc"] = round(float(roc_auc_score(y, np.r_[in_sim, oos_sim])), 4)
    if in_ood_score is not None and oos_ood_score is not None:
        y = np.r_[np.ones(len(in_ood_score)), np.zeros(len(oos_ood_score))]
        oos["ood_score_auroc"] = round(float(roc_auc_score(y, np.r_[in_ood_score, oos_ood_score])), 4)

    report = {
        "model": {k: service.metadata.get(k) for k in ("model_name", "embedding_model", "temperature", "trained_at")},
        "thresholds": {"acceptance": engine.threshold, "out_of_scope": engine.ood_threshold},
        "in_scope_test": test,
        "out_of_scope_test": oos,
        "handwritten": evaluate_handwritten(service, engine, handwritten) if handwritten is not None else {},
        "baseline": baseline,
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if prediction_fn is not None:
        report["latency"] = measure_latency(prediction_fn, in_scope["instruction"].astype(str).tolist()[:100])
    report["targets"] = check_targets(report)
    report["all_targets_met"] = all(t["met"] for t in report["targets"].values())
    return report


def fmt(value, percent=True):
    if value is None:
        return "—"
    return f"{value * 100:.1f}%" if percent else f"{value}"


def render_model_card(report: dict, metadata: dict) -> str:
    test, oos, hand, targets = report["in_scope_test"], report["out_of_scope_test"], report["handwritten"], report["targets"]
    rows = [
        ("Accepted predictions that are correct", targets["accepted_precision"], True, "≥"),
        ("Banking77 messages rejected as out of scope", targets["out_of_scope_reject_rate"], True, "≥"),
        ("In-scope messages wrongly rejected", targets["false_reject_rate"], True, "≤"),
        ("Prediction latency, 95th percentile", targets["p95_latency_ms"], False, "<"),
    ]
    target_lines = "\n".join(
        f"| {name} | {sign} {fmt(t['target'], pct) if pct else str(t['target']) + ' ms'} | "
        f"{fmt(t['value'], pct) if pct else ('—' if t['value'] is None else str(t['value']) + ' ms')} | {'✅' if t['met'] else '❌'} |"
        for name, t, pct, sign in rows
    )
    rc_lines = "\n".join(f"| {r['threshold']:.2f} | {fmt(r['precision'])} | {fmt(r['coverage'])} |" for r in test["risk_coverage"])
    ood_weight = float(metadata.get("ood_confidence_weight", 0.0))
    ood_rule = (
        f"Confidence-adjusted score < {report['thresholds']['out_of_scope']} "
        f"(centroid similarity and max intent confidence; weight={ood_weight:g})"
        if ood_weight
        else f"Similarity to the nearest intent centroid < {report['thresholds']['out_of_scope']}"
    )

    return f"""# Model Card: {metadata.get('model_name', 'hybrid intent classifier')}

_Generated by `python -m app.experiments.evaluate` on {report['evaluated_at']}. Do not edit by hand._

## Overview

| Field | Value |
|---|---|
| Task | Single-label intent classification of English retail support messages, with out-of-scope detection |
| Intended use | Agent copilot: pre-fill the intent for a support agent who always reviews it |
| Not intended for | Replying to customers without human review; non-English or non-retail messages |
| Architecture | Character TF-IDF + `{metadata.get('embedding_model')}` embeddings → logistic regression |
| Calibration | Temperature scaling, T = {metadata.get('temperature')} |
| Intents | {len(metadata.get('classes', []))} |
| Training examples | {metadata.get('train_size')} (Bitext) |
| Trained | {metadata.get('trained_at')} |

## Decision policy

| Result | Rule |
|---|---|
| `out_of_scope` | {ood_rule} |
| `accepted` | Calibrated confidence ≥ {report['thresholds']['acceptance']} |
| `needs_review` | Everything else |

## Targets

| Metric | Target | Result | Met |
|---|---|---|---|
{target_lines}

## Results

| Dataset | Size | Accuracy | Macro F1 | Accepted precision | Coverage | Out of scope rejected |
|---|---|---|---|---|---|---|
| Bitext test (in scope) | {test['size']} | {fmt(test['accuracy'])} | {fmt(test['macro_f1'])} | {fmt(test['accepted_precision'])} | {fmt(test['coverage'])} | {fmt(test['false_reject_rate'])} (wrongly) |
| Banking77 test (out of scope) | {oos.get('size', '—')} | — | — | — | — | {fmt(oos.get('reject_rate'))} |
| Hand-written (in scope) | {hand.get('in_scope_size', '—')} | {fmt(hand.get('accuracy'))} | — | {fmt(hand.get('accepted_precision'))} | {fmt(hand.get('coverage'))} | {fmt(hand.get('false_reject_rate'))} (wrongly) |
| Hand-written (out of scope) | {hand.get('out_of_scope_size', '—')} | — | — | — | — | {fmt(hand.get('out_of_scope_reject_rate'))} |

- Expected calibration error on Bitext test: {test['ece']}
- In-scope vs out-of-scope separation (centroid similarity AUROC): {oos.get('similarity_auroc', '—')}
- Final out-of-scope score AUROC: {oos.get('ood_score_auroc', '—')}

## Precision–coverage trade-off (Bitext test)

| Threshold | Accepted precision | Coverage |
|---|---|---|
{rc_lines}

## Limitations

- Bitext is synthetic and template-generated, so Bitext metrics overstate real-world accuracy. Compare against the hand-written results.
- Banking77 represents one kind of out-of-scope traffic; other domains may behave differently.
- The hand-written set is small (about 150 messages), so its rates have wide error margins.
- English only.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strict", action="store_true", help="Exit with status 1 if any target is missed")
    args = parser.parse_args()

    from app.services.prediction_service import get_prediction_service

    settings = get_settings()
    processed = settings.data_dir / "processed"
    prediction_service = get_prediction_service()
    service, engine = prediction_service.intent_service, prediction_service.decision_engine

    in_scope = pd.read_csv(processed / "bitext_test.csv")
    banking_path = processed / "banking77_test.csv"
    out_of_scope = pd.read_csv(banking_path) if banking_path.exists() else None
    handwritten = pd.read_csv(HANDWRITTEN_PATH) if HANDWRITTEN_PATH.exists() else None

    report = run_evaluation(service, engine, in_scope, out_of_scope, handwritten, prediction_service.predict)

    if report["handwritten"].get("unknown_labels"):
        logger.warning("Hand-written labels not in the model's intents (skipped): %s", report["handwritten"]["unknown_labels"])

    report_path = settings.model_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    MODEL_CARD_PATH.write_text(render_model_card(report, service.metadata), encoding="utf-8")

    for name, target in report["targets"].items():
        logger.info("%-26s value=%-8s target=%-6s %s", name, target["value"], target["target"], "MET" if target["met"] else "MISSED")
    logger.info("Report: %s | Model card: %s", report_path, MODEL_CARD_PATH)

    if args.strict and not report["all_targets_met"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

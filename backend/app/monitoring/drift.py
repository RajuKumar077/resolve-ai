"""Drift detection: compare recent production traffic against the validation baseline.

Population Stability Index (PSI): < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.

Run from backend/:
    python -m app.monitoring.drift --days 7
"""

import argparse
import json
from datetime import UTC

import numpy as np
from sqlalchemy import select

from app.core.config import get_settings
from app.db.models import Prediction
from app.db.session import get_session_factory


BINS = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001])
PSI_WARN, PSI_ALERT = 0.1, 0.25


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    expected = np.clip(expected / expected.sum(), eps, None)
    actual = np.clip(actual / actual.sum(), eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def histogram(values, bins=BINS) -> np.ndarray:
    return np.histogram(np.asarray(values, dtype=float), bins=bins)[0].astype(float)


def categorical_psi(expected: dict[str, float], actual: dict[str, float]) -> float:
    keys = sorted(set(expected) | set(actual))
    return psi(np.array([expected.get(k, 0) for k in keys], float), np.array([actual.get(k, 0) for k in keys], float))


def level(value: float) -> str:
    return "alert" if value > PSI_ALERT else "warn" if value > PSI_WARN else "ok"


def main():
    from datetime import datetime, timedelta

    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()

    settings = get_settings()
    report = json.loads((settings.model_dir / "eval_report.json").read_text())
    baseline = report.get("baseline", {})
    if not baseline:
        raise SystemExit("eval_report.json has no 'baseline' section. Re-run: python -m app.experiments.evaluate")

    since = datetime.now(UTC) - timedelta(days=args.days)
    with get_session_factory()() as db:
        rows = db.execute(select(Prediction.probability, Prediction.predicted_intent).where(Prediction.created_at >= since)).all()
    if not rows:
        raise SystemExit("No predictions in the window.")

    confidences = [r[0] for r in rows]
    intents: dict[str, float] = {}
    for _, intent in rows:
        intents[intent] = intents.get(intent, 0) + 1

    confidence_psi = psi(np.array(baseline["confidence_histogram"], float), histogram(confidences))
    intent_psi = categorical_psi(baseline["intent_distribution"], intents)
    result = {
        "window_days": args.days,
        "predictions": len(rows),
        "confidence_psi": round(confidence_psi, 4), "confidence_level": level(confidence_psi),
        "intent_psi": round(intent_psi, 4), "intent_level": level(intent_psi),
    }
    print(json.dumps(result, indent=2))
    if "alert" in (result["confidence_level"], result["intent_level"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

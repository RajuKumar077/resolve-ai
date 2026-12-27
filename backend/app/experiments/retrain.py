"""Retrain with agent feedback and promote only if the candidate passes the evaluation gate.

Steps:
  1. Train a candidate on Bitext train + agent corrections (from the database) into models/candidates/<version>/.
  2. Evaluate it on the same held-out sets as production.
  3. Promote (copy over models/saved/) only if all targets are met AND accepted precision and coverage
     do not regress by more than RESOLVEAI_PROMOTION_TOLERANCE versus the current model.
  4. Log params/metrics to MLflow when RESOLVEAI_MLFLOW_TRACKING_URI is set.

Run from backend/:
    python -m app.experiments.retrain              # train + evaluate + promote if better
    python -m app.experiments.retrain --dry-run    # train + evaluate, never promote
Then reload the API without restarting:  POST /api/v1/admin/reload-model
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
from datetime import UTC, datetime

import pandas as pd

from app.core.config import get_settings
from app.db.models import ModelVersion
from app.db.session import get_session_factory, init_db
from app.services.ticket_service import labelled_feedback


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("retrain")

GATED_METRICS = ("accepted_precision", "coverage")


def export_training_set(work_dir, settings) -> int:
    """Bitext train + feedback corrections, written where train_hybrid expects it. Returns number of feedback rows."""
    processed = settings.data_dir / "processed"
    base = pd.read_csv(processed / "bitext_train.csv")
    with get_session_factory()() as db:
        corrections = labelled_feedback(db)

    if corrections:
        extra = pd.DataFrame(corrections, columns=["instruction", "intent"])
        base = pd.concat([base[["instruction", "intent"]], extra], ignore_index=True)

    target = work_dir / "data" / "processed"
    target.mkdir(parents=True, exist_ok=True)
    base.to_csv(target / "bitext_train.csv", index=False)
    for name in (
        "bitext_validation.csv",
        "bitext_test.csv",
        "banking77_validation.csv",
        "banking77_test.csv",
        "bitext_knowledge.csv",
    ):
        if (processed / name).exists():
            shutil.copy(processed / name, target / name)
    return len(corrections)


def run_module(module: str, env_overrides: dict, extra_args: list[str] | None = None) -> None:
    import os

    env = {**os.environ, **env_overrides}
    subprocess.run([sys.executable, "-m", module, *(extra_args or [])], check=True, env=env)


def compare(candidate: dict, production: dict | None, tolerance: float) -> tuple[bool, list[str]]:
    reasons = []
    if not candidate.get("all_targets_met"):
        reasons.append("candidate misses one or more targets")
    if production:
        for metric in GATED_METRICS:
            new = candidate["in_scope_test"].get(metric) or 0
            old = production["in_scope_test"].get(metric) or 0
            if new < old - tolerance:
                reasons.append(f"{metric} regressed {old:.4f} -> {new:.4f}")
    return not reasons, reasons


def log_to_mlflow(settings, version: str, report: dict, feedback_rows: int, promoted: bool) -> None:
    if not settings.mlflow_tracking_uri:
        return
    try:
        import mlflow
    except ImportError:
        logger.warning("RESOLVEAI_MLFLOW_TRACKING_URI is set but mlflow is not installed")
        return
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("resolveai-intent")
    with mlflow.start_run(run_name=version):
        mlflow.log_params({"version": version, "feedback_rows": feedback_rows, "promoted": promoted})
        test = report["in_scope_test"]
        mlflow.log_metrics({k: v for k, v in {
            "accuracy": test.get("accuracy"), "macro_f1": test.get("macro_f1"), "ece": test.get("ece"),
            "accepted_precision": test.get("accepted_precision"), "coverage": test.get("coverage"),
            "ood_reject_rate": report["out_of_scope_test"].get("reject_rate"),
        }.items() if v is not None})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    init_db()
    version = datetime.now(UTC).strftime("v%Y%m%d-%H%M%S")
    candidate_root = settings.model_dir.parent / "candidates" / version
    candidate_models = candidate_root / "models"

    feedback_rows = export_training_set(candidate_root, settings)
    logger.info("Training candidate %s with %d feedback corrections", version, feedback_rows)

    env = {"RESOLVEAI_DATA_DIR": str(candidate_root / "data"), "RESOLVEAI_MODEL_DIR": str(candidate_models)}
    run_module("app.experiments.classification.train_hybrid", env)
    run_module("app.experiments.evaluate", {**env, "RESOLVEAI_MODEL_CARD_PATH": str(candidate_root / "MODEL_CARD.md")})

    candidate_report = json.loads((candidate_models / "eval_report.json").read_text())
    production_path = settings.model_dir / "eval_report.json"
    production_report = json.loads(production_path.read_text()) if production_path.exists() else None

    ok, reasons = compare(candidate_report, production_report, settings.promotion_tolerance)
    promote = ok and not args.dry_run

    with get_session_factory()() as db:
        db.add(ModelVersion(version=version, stage="production" if promote else "candidate",
                            metrics=candidate_report["in_scope_test"], artifact_path=str(candidate_models)))
        if promote:
            db.query(ModelVersion).filter(ModelVersion.stage == "production", ModelVersion.version != version) \
                .update({"stage": "archived"})
        db.commit()

    if promote:
        backup = settings.model_dir.parent / "archive" / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        if settings.model_dir.exists():
            shutil.copytree(settings.model_dir, backup)
        shutil.copytree(candidate_models, settings.model_dir, dirs_exist_ok=True)
        logger.info("Promoted %s (previous model archived to %s). Call POST /api/v1/admin/reload-model.", version, backup)
    else:
        logger.info("Not promoted: %s", "; ".join(reasons) if reasons else "dry run")

    log_to_mlflow(settings, version, candidate_report, feedback_rows, promote)


if __name__ == "__main__":
    main()

"""Train, calibrate and save the hybrid intent classifier served by the API.

Pipeline:
  1. Fit character TF-IDF on the training split; encode all splits with MiniLM.
  2. Train logistic regression on [TF-IDF | embeddings].
  3. Fit a temperature on the validation split so probabilities match accuracy.
  4. Compute one embedding centroid per intent for out-of-scope scoring.
  5. Derive both decision thresholds from validation data and the Phase 1 targets.

Outputs (backend/app/models/saved/):
  hybrid_tfidf.joblib, hybrid_classifier.joblib, hybrid_centroids.npy, hybrid_metadata.json

Run from backend/:
    python -m app.experiments.classification.train_hybrid
"""

import argparse
import json
import logging
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from app.core.config import get_settings
from app.ml.calibration import calibrated_proba, classifier_logits, expected_calibration_error, fit_temperature
from app.ml.ood import compute_centroids, confidence_adjusted_similarity, max_similarity
from app.ml.thresholds import (
    MAX_FALSE_REJECT,
    MIN_OOD_REJECT,
    OOD_CALIBRATION_MARGIN,
    TARGET_PRECISION,
    select_acceptance_threshold,
    select_ood_score,
)
from app.services.intent_service import (
    CENTROIDS_FILE,
    CLASSIFIER_FILE,
    METADATA_FILE,
    VECTORIZER_FILE,
    build_features,
    encode,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_hybrid")

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RANDOM_STATE = 42


def load_split(name: str) -> tuple[list[str], np.ndarray]:
    path = get_settings().data_dir / "processed" / f"bitext_{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m app.prepare_datasets")
    df = pd.read_csv(path)
    return df["instruction"].astype(str).tolist(), df["intent"].astype(str).to_numpy()


def load_banking77_validation() -> list[str]:
    path = get_settings().data_dir / "processed" / "banking77_validation.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m app.prepare_datasets")
    return pd.read_csv(path)["text"].astype(str).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--C", type=float, default=10.0, help="Inverse regularization strength")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")
    X_ood_val = load_banking77_validation()
    logger.info("Loaded %d training, %d in-scope validation and %d out-of-scope validation examples",
                len(X_train), len(X_val), len(X_ood_val))

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    vectorizer.fit(X_train)

    logger.info("Encoding with %s", args.embedding_model)
    embedding_model = SentenceTransformer(args.embedding_model)
    train_embeddings = encode(embedding_model, X_train)
    val_embeddings = encode(embedding_model, X_val)
    ood_val_embeddings = encode(embedding_model, X_ood_val)

    train_features = build_features(vectorizer, train_embeddings, X_train)
    val_features = build_features(vectorizer, val_embeddings, X_val)
    ood_val_features = build_features(vectorizer, ood_val_embeddings, X_ood_val)

    logger.info("Training classifier on %s features", train_features.shape)
    classifier = LogisticRegression(C=args.C, max_iter=2000, random_state=RANDOM_STATE)
    classifier.fit(train_features, y_train)
    classes = classifier.classes_

    # Calibration (validation split)
    val_logits = classifier_logits(classifier, val_features)
    ood_val_logits = classifier_logits(classifier, ood_val_features)
    val_label_idx = np.searchsorted(classes, y_val)
    raw_proba = calibrated_proba(val_logits, 1.0)
    temperature = fit_temperature(val_logits, val_label_idx)
    val_proba = calibrated_proba(val_logits, temperature)
    ood_val_proba = calibrated_proba(ood_val_logits, temperature)

    y_pred = classes[val_proba.argmax(axis=1)]
    correct = y_pred == y_val
    ece_before = expected_calibration_error(raw_proba.max(axis=1), correct)
    ece_after = expected_calibration_error(val_proba.max(axis=1), correct)
    logger.info("Temperature %.3f: ECE %.4f -> %.4f", temperature, ece_before, ece_after)

    # Calibrate the OOD score and cutoff on held-out in-scope and out-of-scope validation data.
    centroids = compute_centroids(train_embeddings, y_train, classes)
    val_similarity = max_similarity(val_embeddings, centroids)
    ood_val_similarity = max_similarity(ood_val_embeddings, centroids)
    ood_selection = select_ood_score(
        val_similarity,
        val_proba.max(axis=1),
        ood_val_similarity,
        ood_val_proba.max(axis=1),
    )
    ood_confidence_weight = ood_selection["confidence_weight"]
    ood_threshold = ood_selection["threshold"]
    val_ood_score = confidence_adjusted_similarity(val_similarity, val_proba.max(axis=1), ood_confidence_weight)

    # Acceptance threshold on messages that pass the out-of-scope check.
    in_scope = val_ood_score >= ood_threshold
    acceptance = select_acceptance_threshold(val_proba.max(axis=1)[in_scope], correct[in_scope], TARGET_PRECISION)
    if not acceptance["target_met"]:
        logger.warning("Precision target %.2f not reachable on validation; using most precise threshold", TARGET_PRECISION)
    logger.info("Thresholds: acceptance=%.2f (precision %.4f, coverage %.4f), out_of_scope=%.4f",
                acceptance["threshold"], acceptance["precision"] or 0, acceptance["coverage"], ood_threshold)
    logger.info(
        "OOD validation: weight=%.2f, false_reject=%.4f (budget %.2f), out_of_scope_reject=%.4f (target %.2f)",
        ood_confidence_weight,
        ood_selection["validation_false_reject_rate"],
        MAX_FALSE_REJECT - OOD_CALIBRATION_MARGIN,
        ood_selection["validation_ood_reject_rate"],
        MIN_OOD_REJECT,
    )
    if not ood_selection["target_met"]:
        logger.warning("OOD validation targets are not jointly met; inspect the evaluation report before promotion.")

    metrics = {
        "validation_accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
        "validation_macro_f1": round(float(f1_score(y_val, y_pred, average="macro")), 4),
        "validation_ece_raw": round(ece_before, 4),
        "validation_ece_calibrated": round(ece_after, 4),
        "validation_accepted_precision": round(acceptance["precision"] or 0.0, 4),
        "validation_coverage": round(acceptance["coverage"], 4),
        "validation_false_reject_rate": round(ood_selection["validation_false_reject_rate"], 4),
        "validation_out_of_scope_reject_rate": round(ood_selection["validation_ood_reject_rate"], 4),
    }
    logger.info("Validation metrics: %s", metrics)

    model_dir = get_settings().model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, model_dir / VECTORIZER_FILE)
    joblib.dump(classifier, model_dir / CLASSIFIER_FILE)
    np.save(model_dir / CENTROIDS_FILE, centroids)

    metadata = {
        "model_name": "hybrid_char_tfidf_logreg",
        "embedding_model": args.embedding_model,
        "classifier": "LogisticRegression",
        "hyperparameters": {"C": args.C, "tfidf_analyzer": "char_wb", "tfidf_ngram_range": [2, 5]},
        "temperature": round(temperature, 4),
        "thresholds": {
            "acceptance": acceptance["threshold"],
            "out_of_scope": round(ood_threshold, 6),
            "targets": {
                "precision": TARGET_PRECISION,
                "max_false_reject": MAX_FALSE_REJECT,
                "min_ood_reject": MIN_OOD_REJECT,
            },
            "target_met": acceptance["target_met"] and ood_selection["target_met"],
        },
        "ood_confidence_weight": ood_confidence_weight,
        "classes": [str(c) for c in classes],
        "num_features": int(train_features.shape[1]),
        "train_size": len(X_train),
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (model_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info("Saved model artifacts to %s", model_dir)


if __name__ == "__main__":
    main()

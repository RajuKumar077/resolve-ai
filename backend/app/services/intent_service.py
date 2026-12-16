import json
import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from app.core.config import get_settings
from app.ml.calibration import calibrated_proba, classifier_logits
from app.ml.ood import confidence_adjusted_similarity, max_similarity


logger = logging.getLogger(__name__)

VECTORIZER_FILE = "hybrid_tfidf.joblib"
CLASSIFIER_FILE = "hybrid_classifier.joblib"
METADATA_FILE = "hybrid_metadata.json"
CENTROIDS_FILE = "hybrid_centroids.npy"
REQUIRED_FILES = (VECTORIZER_FILE, CLASSIFIER_FILE, METADATA_FILE)


class ModelNotAvailableError(RuntimeError):
    """Raised when trained model artifacts are missing."""


def encode(embedding_model, messages: list[str]) -> np.ndarray:
    return embedding_model.encode(messages, normalize_embeddings=True)


def build_features(vectorizer, embeddings: np.ndarray, messages: list[str]):
    """Character TF-IDF + normalized sentence embeddings. Shared by training, evaluation and serving."""
    return hstack([vectorizer.transform(messages), csr_matrix(embeddings)], format="csr")


class IntentService:
    def __init__(self, model_dir: Path):
        missing = [name for name in REQUIRED_FILES if not (model_dir / name).exists()]
        if missing:
            raise ModelNotAvailableError(
                f"Missing model artifacts in {model_dir}: {', '.join(missing)}. "
                "Run: python -m app.experiments.classification.train_hybrid"
            )

        # Imported lazily so the API module imports without the heavy dependency.
        from sentence_transformers import SentenceTransformer

        self.vectorizer = joblib.load(model_dir / VECTORIZER_FILE)
        self.classifier = joblib.load(model_dir / CLASSIFIER_FILE)
        self.metadata = json.loads((model_dir / METADATA_FILE).read_text(encoding="utf-8"))
        self.temperature = float(self.metadata.get("temperature", 1.0))
        self.ood_confidence_weight = float(self.metadata.get("ood_confidence_weight", 0.0))
        self.embedding_model = SentenceTransformer(self.metadata["embedding_model"])

        centroids_path = model_dir / CENTROIDS_FILE
        self.centroids = np.load(centroids_path) if centroids_path.exists() else None

        logger.info(
            "Intent service initialized (model=%s, temperature=%.3f, ood=%s)",
            self.metadata.get("model_name", "hybrid"),
            self.temperature,
            "enabled" if self.centroids is not None else "disabled",
        )

    @property
    def classes(self) -> np.ndarray:
        return self.classifier.classes_

    def score(self, messages: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
        """Calibrated probabilities (n, classes) and nearest-centroid similarity (n,) for a batch."""
        embeddings = encode(self.embedding_model, messages)
        features = build_features(self.vectorizer, embeddings, messages)
        probabilities = calibrated_proba(classifier_logits(self.classifier, features), self.temperature)
        similarity = max_similarity(embeddings, self.centroids) if self.centroids is not None else None
        return probabilities, similarity

    def ood_scores(self, probabilities: np.ndarray, similarity: np.ndarray | None) -> np.ndarray | None:
        if similarity is None:
            return None
        return confidence_adjusted_similarity(similarity, probabilities.max(axis=1), self.ood_confidence_weight)

    def predict(self, message: str, top_k: int = 3):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        message = message.strip()

        probabilities, similarity = self.score([message])
        ood_scores = self.ood_scores(probabilities, similarity)
        probabilities = probabilities[0]
        top_indices = np.argsort(probabilities)[::-1][:top_k]

        predictions = [
            {"intent": str(self.classes[index]), "probability": round(float(probabilities[index]), 4)}
            for index in top_indices
        ]

        return {
            "message": message,
            "predicted_intent": predictions[0]["intent"],
            "predictions": predictions,
            "similarity": None if similarity is None else round(float(similarity[0]), 4),
            "ood_score": None if ood_scores is None else round(float(ood_scores[0]), 4),
        }


@lru_cache
def get_intent_service() -> IntentService:
    return IntentService(get_settings().model_dir)

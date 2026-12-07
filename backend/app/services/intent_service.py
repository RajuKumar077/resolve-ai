
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer


class IntentService:
    def __init__(self):
        project_root = Path(__file__).resolve().parents[3]
        model_dir = project_root / "backend" / "app" / "models" / "saved"

        self.vectorizer = joblib.load(model_dir / "hybrid_tfidf.joblib")
        self.classifier = joblib.load(model_dir / "hybrid_classifier.joblib")

        with open(
            model_dir / "hybrid_metadata.json",
            "r",
            encoding="utf-8"
        ) as file:
            self.metadata = json.load(file)

        embedding_model_name = self.metadata["embedding_model"]
        self.embedding_model = SentenceTransformer(embedding_model_name)

        print("Intent Service initialized successfully.")

    def predict(self, message: str, top_k: int = 3):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        message = message.strip()

        # Generate character TF-IDF features
        tfidf_features = self.vectorizer.transform([message])

        # Generate semantic sentence embeddings
        embeddings = self.embedding_model.encode(
            [message],
            normalize_embeddings=True
        )

        semantic_features = csr_matrix(embeddings)

        # Combine both feature representations
        combined_features = hstack(
            [tfidf_features, semantic_features],
            format="csr"
        )

        # Predict intent probabilities
        probabilities = self.classifier.predict_proba(combined_features)[0]

        # Select top predictions
        top_indices = np.argsort(probabilities)[::-1][:top_k]

        predictions = [
            {
                "intent": self.classifier.classes_[index],
                "probability": round(float(probabilities[index]), 4)
            }
            for index in top_indices
        ]

        return {
            "message": message,
            "predicted_intent": predictions[0]["intent"],
            "predictions": predictions
        }


intent_service = IntentService()

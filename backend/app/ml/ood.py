"""Out-of-scope scoring for the intent classifier."""

import numpy as np


def confidence_adjusted_similarity(similarity: np.ndarray, confidence: np.ndarray, weight: float) -> np.ndarray:
    """Reduce centroid similarity when the intent classifier is uncertain."""
    if weight < 0:
        raise ValueError("Confidence weight cannot be negative.")
    return (similarity - weight * (1 - confidence)) / (1 + weight)


def compute_centroids(embeddings: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """One L2-normalized mean embedding per class, in the order of `classes`."""
    centroids = np.vstack([embeddings[labels == label].mean(axis=0) for label in classes])
    return centroids / np.linalg.norm(centroids, axis=1, keepdims=True)


def max_similarity(embeddings: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Highest cosine similarity per message. Inputs are assumed L2-normalized."""
    return (embeddings @ centroids.T).max(axis=1)

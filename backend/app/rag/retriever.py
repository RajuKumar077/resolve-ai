"""Knowledge-base retrieval over approved support answers (data/processed/bitext_knowledge.csv).

Two interchangeable stores:
  memory    NumPy cosine search, loaded at startup. Zero infrastructure; fine up to ~100k answers.
  pgvector  Postgres + pgvector, for persistence and scale (app.rag.pgvector_store).

Both return the same shape: [{"id", "intent", "instruction", "response", "score"}].
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class KnowledgeItem:
    id: int
    intent: str
    instruction: str
    response: str


class Retriever(Protocol):
    def search(self, query_embedding: np.ndarray, intent: str | None, top_k: int) -> list[dict]: ...


def load_knowledge(path, max_per_intent: int | None = 200) -> list[KnowledgeItem]:
    """One row per distinct answer, capped per intent to keep the index small and diverse."""
    frame = pd.read_csv(path).dropna(subset=["response"]).drop_duplicates(subset=["intent", "response"])
    if max_per_intent:
        frame = frame.groupby("intent", group_keys=False).head(max_per_intent)
    return [
        KnowledgeItem(int(index), str(row.intent), str(row.instruction), str(row.response))
        for index, row in enumerate(frame.itertuples(index=False))
    ]


class InMemoryRetriever:
    def __init__(self, items: list[KnowledgeItem], embeddings: np.ndarray):
        if len(items) != len(embeddings):
            raise ValueError("items and embeddings must have the same length")
        self.items = items
        self.embeddings = embeddings
        self.intents = np.array([item.intent for item in items])

    def search(self, query_embedding: np.ndarray, intent: str | None, top_k: int) -> list[dict]:
        scores = self.embeddings @ query_embedding
        candidates = np.flatnonzero(self.intents == intent) if intent else np.arange(len(self.items))
        if len(candidates) == 0:
            candidates = np.arange(len(self.items))
        best = candidates[np.argsort(scores[candidates])[::-1][:top_k]]
        return [{**self.items[i].__dict__, "score": round(float(scores[i]), 4)} for i in best]


def build_retriever(settings, embedding_model) -> Retriever:
    if settings.vector_store == "pgvector":
        from app.rag.pgvector_store import PgVectorRetriever

        return PgVectorRetriever(settings.database_url)

    items = load_knowledge(settings.knowledge_path)
    # Index the customer phrasing: incoming messages are matched against similar past questions.
    embeddings = embedding_model.encode([item.instruction for item in items], normalize_embeddings=True)
    return InMemoryRetriever(items, np.asarray(embeddings))

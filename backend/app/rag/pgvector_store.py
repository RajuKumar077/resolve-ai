"""Postgres + pgvector knowledge store.

Setup: `docker compose up postgres` (image pgvector/pgvector), then
    python -m app.rag.index_knowledge
"""

import numpy as np
from sqlalchemy import create_engine, text


TABLE = "knowledge_items"
DIMENSION = 384  # all-MiniLM-L6-v2


def _vector_literal(vector: np.ndarray) -> str:
    return "[" + ",".join(f"{value:.6f}" for value in vector) + "]"


class PgVectorRetriever:
    def __init__(self, database_url: str):
        if not database_url.startswith("postgresql"):
            raise ValueError("pgvector requires a PostgreSQL RESOLVEAI_DATABASE_URL")
        self.engine = create_engine(database_url, pool_pre_ping=True)

    def ensure_schema(self, dimension: int = DIMENSION) -> None:
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS {TABLE} (
                    id INTEGER PRIMARY KEY,
                    intent VARCHAR(100) NOT NULL,
                    instruction TEXT NOT NULL,
                    response TEXT NOT NULL,
                    embedding vector({dimension}) NOT NULL
                )"""))
            conn.execute(text(f"CREATE INDEX IF NOT EXISTS {TABLE}_intent_idx ON {TABLE} (intent)"))
            conn.execute(text(f"CREATE INDEX IF NOT EXISTS {TABLE}_embedding_idx ON {TABLE} USING hnsw (embedding vector_cosine_ops)"))

    def upsert(self, items, embeddings: np.ndarray) -> None:
        rows = [
            {"id": item.id, "intent": item.intent, "instruction": item.instruction,
             "response": item.response, "embedding": _vector_literal(vector)}
            for item, vector in zip(items, embeddings, strict=True)
        ]
        with self.engine.begin() as conn:
            conn.execute(text(f"""
                INSERT INTO {TABLE} (id, intent, instruction, response, embedding)
                VALUES (:id, :intent, :instruction, :response, CAST(:embedding AS vector))
                ON CONFLICT (id) DO UPDATE SET intent = EXCLUDED.intent, instruction = EXCLUDED.instruction,
                    response = EXCLUDED.response, embedding = EXCLUDED.embedding"""), rows)

    def search(self, query_embedding: np.ndarray, intent: str | None, top_k: int) -> list[dict]:
        where = "WHERE intent = :intent" if intent else ""
        query = text(f"""
            SELECT id, intent, instruction, response, 1 - (embedding <=> CAST(:query AS vector)) AS score
            FROM {TABLE} {where}
            ORDER BY embedding <=> CAST(:query AS vector)
            LIMIT :k""")
        with self.engine.connect() as conn:
            rows = conn.execute(query, {"query": _vector_literal(query_embedding), "intent": intent, "k": top_k}).mappings().all()
        if not rows and intent:
            return self.search(query_embedding, None, top_k)
        return [{**row, "score": round(float(row["score"]), 4)} for row in rows]

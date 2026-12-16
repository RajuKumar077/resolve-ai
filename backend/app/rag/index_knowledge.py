"""Embed the knowledge base and load it into pgvector.

Run from backend/ (requires RESOLVEAI_VECTOR_STORE=pgvector and a Postgres DATABASE_URL):
    python -m app.rag.index_knowledge
"""

import logging

from app.core.config import get_settings
from app.rag.pgvector_store import PgVectorRetriever
from app.rag.retriever import load_knowledge


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("index_knowledge")

BATCH_SIZE = 512


def main():
    import json

    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    metadata = json.loads((settings.model_dir / "hybrid_metadata.json").read_text())
    embedding_model = SentenceTransformer(metadata["embedding_model"])

    items = load_knowledge(settings.knowledge_path)
    store = PgVectorRetriever(settings.database_url)
    store.ensure_schema(embedding_model.get_sentence_embedding_dimension())

    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start:start + BATCH_SIZE]
        embeddings = embedding_model.encode([item.instruction for item in batch], normalize_embeddings=True)
        store.upsert(batch, embeddings)
        logger.info("Indexed %d / %d", min(start + BATCH_SIZE, len(items)), len(items))


if __name__ == "__main__":
    main()

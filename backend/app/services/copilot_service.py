"""Copilot: classify -> retrieve approved answers -> draft a cited reply with guardrails."""

import logging
from collections.abc import Iterator
from functools import lru_cache

import numpy as np

from app.core.config import get_settings
from app.llm.base import LLMClient, LLMError
from app.llm.factory import get_llm_client
from app.llm.prompts import INSUFFICIENT_CONTEXT, SYSTEM_PROMPT, build_user_prompt, extract_citations
from app.rag.retriever import Retriever, build_retriever
from app.security.pii import redact
from app.services.prediction_service import PredictionService, get_prediction_service


logger = logging.getLogger(__name__)


class CopilotService:
    def __init__(self, prediction_service: PredictionService, retriever: Retriever | None, llm: LLMClient | None,
                 embed_fn, retrieval_top_k: int = 4, min_retrieval_score: float = 0.35, redact_pii: bool = True):
        self.prediction_service = prediction_service
        self.retriever = retriever
        self.llm = llm
        self.embed_fn = embed_fn
        self.retrieval_top_k = retrieval_top_k
        self.min_retrieval_score = min_retrieval_score
        self.redact_pii = redact_pii

    def _prepare(self, message: str) -> tuple[dict, list[dict], str | None, str]:
        """Shared first half of assist/stream: prediction, sources, skip reason, safe message."""
        safe_message = redact(message) if self.redact_pii else message
        prediction = self.prediction_service.predict(safe_message)

        if prediction["decision"] == "out_of_scope":
            return prediction, [], "out_of_scope", safe_message
        if self.retriever is None or self.llm is None:
            return prediction, [], "llm_disabled", safe_message

        query = np.asarray(self.embed_fn([safe_message]))[0]
        sources = [s for s in self.retriever.search(query, prediction["predicted_intent"], self.retrieval_top_k)
                   if s["score"] >= self.min_retrieval_score]
        if not sources:
            return prediction, [], "no_relevant_sources", safe_message
        return prediction, sources, None, safe_message

    def _finalize(self, prediction: dict, sources: list[dict], draft: str | None, skip_reason: str | None) -> dict:
        citations, invalid = ([], [])
        if draft is not None:
            draft = draft.strip()
            if draft == INSUFFICIENT_CONTEXT:
                draft, skip_reason = None, "insufficient_context"
            else:
                citations, invalid = extract_citations(draft, len(sources))
                if not citations:
                    skip_reason = "uncited_draft"   # keep the draft but flag it

        return {
            "prediction": prediction,
            "draft": draft,
            "draft_status": "drafted" if draft and skip_reason is None else (skip_reason or "skipped"),
            "citations": [{"number": n, **sources[n - 1]} for n in citations],
            "invalid_citations": invalid,
            "sources": sources,
            "llm_model": getattr(self.llm, "model", None),
        }

    def assist(self, message: str) -> dict:
        prediction, sources, skip_reason, safe_message = self._prepare(message)
        draft = None
        if skip_reason is None:
            try:
                draft = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(safe_message, prediction["predicted_intent"], sources))
            except LLMError as error:
                logger.warning("LLM unavailable: %s", error)
                skip_reason = "llm_error"
        return self._finalize(prediction, sources, draft, skip_reason)

    def stream(self, message: str) -> Iterator[tuple[str, dict]]:
        """Yields (event, data): 'prediction', many 'token', then 'done' (or 'error')."""
        prediction, sources, skip_reason, safe_message = self._prepare(message)
        yield "prediction", {"prediction": prediction, "sources": sources}

        draft = None
        if skip_reason is None:
            parts = []
            try:
                for token in self.llm.stream(SYSTEM_PROMPT, build_user_prompt(safe_message, prediction["predicted_intent"], sources)):
                    parts.append(token)
                    yield "token", {"text": token}
                draft = "".join(parts)
            except LLMError as error:
                logger.warning("LLM stream failed: %s", error)
                skip_reason = "llm_error"
        yield "done", self._finalize(prediction, sources, draft, skip_reason)


@lru_cache
def get_copilot_service() -> CopilotService:
    settings = get_settings()
    prediction_service = get_prediction_service()
    embedding_model = prediction_service.intent_service.embedding_model
    llm = get_llm_client()
    retriever = None
    if llm is not None and settings.knowledge_path.exists():
        retriever = build_retriever(settings, embedding_model)
    elif llm is not None:
        logger.warning("Knowledge base not found at %s; drafting disabled", settings.knowledge_path)

    return CopilotService(
        prediction_service=prediction_service,
        retriever=retriever,
        llm=llm,
        embed_fn=lambda texts: embedding_model.encode(texts, normalize_embeddings=True),
        retrieval_top_k=settings.retrieval_top_k,
        min_retrieval_score=settings.min_retrieval_score,
        redact_pii=settings.redact_pii,
    )

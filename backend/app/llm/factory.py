from functools import lru_cache

from app.core.config import get_settings
from app.llm.base import LLMClient


@lru_cache
def get_llm_client() -> LLMClient | None:
    """Configured LLM client, or None when RESOLVEAI_LLM_PROVIDER=none (classification-only mode)."""
    settings = get_settings()

    if settings.llm_provider == "ollama":
        from app.llm.ollama import OllamaClient

        return OllamaClient(settings.llm_base_url, settings.llm_model, settings.llm_timeout_seconds, settings.llm_temperature)

    if settings.llm_provider == "openai":
        from app.llm.openai_compat import OpenAICompatibleClient

        return OpenAICompatibleClient(settings.llm_base_url, settings.llm_model, settings.llm_api_key_value,
                                      settings.llm_timeout_seconds, settings.llm_temperature)

    return None

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

DEFAULT_ACCEPTANCE_THRESHOLD = 0.70
PLACEHOLDER_PREFIX = "__REPLACE"


class Settings(BaseSettings):
    """Runtime configuration, overridable via RESOLVEAI_* environment variables or backend/.env.

    Thresholds left unset are taken from the trained model's metadata (data-driven).
    Secrets default to empty; values starting with "__REPLACE" are treated as unset.
    """

    model_config = SettingsConfigDict(
        env_prefix="RESOLVEAI_",
        env_file=BACKEND_DIR / ".env",
        extra="ignore",
        protected_namespaces=(),
    )

    # Phase 0-1: model
    model_dir: Path = BACKEND_DIR / "app" / "models" / "saved"
    data_dir: Path = PROJECT_ROOT / "data"
    decision_threshold: float | None = Field(default=None, ge=0, le=1)
    ood_threshold: float | None = Field(default=None, ge=-1, le=1)
    top_k: int = Field(default=3, ge=1)
    preload_model: bool = True

    # Phase 2: copilot (retrieval + LLM)
    llm_provider: Literal["none", "ollama", "openai"] = "ollama"
    llm_model: str = "llama3.1:8b"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""                       # only for provider "openai" (any OpenAI-compatible endpoint)
    llm_timeout_seconds: float = 60.0
    llm_temperature: float = 0.2
    vector_store: Literal["memory", "pgvector"] = "memory"
    retrieval_top_k: int = Field(default=4, ge=1)
    min_retrieval_score: float = Field(default=0.35, ge=-1, le=1)
    redact_pii: bool = True

    # Phase 3: persistence + learning loop
    database_url: str = f"sqlite:///{BACKEND_DIR / 'resolveai.db'}"
    mlflow_tracking_uri: str = ""
    promotion_tolerance: float = Field(default=0.005, ge=0)

    # Phase 4: production
    api_keys: str = ""                          # comma-separated; empty = auth disabled (development only)
    cors_origins: str = "http://localhost:5173"
    rate_limit: str = "60/minute"
    rate_limit_enabled: bool = True
    log_json: bool = False
    log_level: str = "INFO"
    otel_endpoint: str = ""                     # e.g. http://otel-collector:4318

    @staticmethod
    def _is_set(value: str) -> bool:
        return bool(value) and not value.startswith(PLACEHOLDER_PREFIX)

    @property
    def api_key_list(self) -> list[str]:
        return [key.strip() for key in self.api_keys.split(",") if self._is_set(key.strip())]

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def llm_api_key_value(self) -> str | None:
        return self.llm_api_key if self._is_set(self.llm_api_key) else None

    @property
    def knowledge_path(self) -> Path:
        return self.data_dir / "processed" / "bitext_knowledge.csv"


@lru_cache
def get_settings() -> Settings:
    return Settings()

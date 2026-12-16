from collections.abc import Iterator
from typing import Protocol


class LLMError(RuntimeError):
    """Raised when the LLM backend is unreachable or returns an error."""


class LLMClient(Protocol):
    """Minimal chat interface so providers can be swapped without touching business logic."""

    model: str

    def generate(self, system: str, user: str) -> str: ...

    def stream(self, system: str, user: str) -> Iterator[str]: ...

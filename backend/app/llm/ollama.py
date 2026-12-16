"""Local LLM via Ollama (https://ollama.com). No API key required."""

import json
from collections.abc import Iterator

import httpx

from app.llm.base import LLMError


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: float = 60.0, temperature: float = 0.2):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

    def _payload(self, system: str, user: str, stream: bool) -> dict:
        return {
            "model": self.model,
            "stream": stream,
            "options": {"temperature": self.temperature},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }

    def generate(self, system: str, user: str) -> str:
        try:
            response = httpx.post(f"{self.base_url}/api/chat", json=self._payload(system, user, False), timeout=self.timeout)
            response.raise_for_status()
            return response.json()["message"]["content"]
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise LLMError(f"Ollama request failed: {error}") from error

    def stream(self, system: str, user: str) -> Iterator[str]:
        try:
            payload = self._payload(system, user, True)
            with httpx.stream("POST", f"{self.base_url}/api/chat", json=payload, timeout=self.timeout) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if content := chunk.get("message", {}).get("content"):
                        yield content
                    if chunk.get("done"):
                        break
        except (httpx.HTTPError, ValueError) as error:
            raise LLMError(f"Ollama stream failed: {error}") from error

"""Any OpenAI-compatible chat completions endpoint (OpenAI, Azure OpenAI, vLLM, internal gateways).

Requires RESOLVEAI_LLM_API_KEY. The base URL should include the API version prefix, e.g. https://api.openai.com/v1
"""

import json
from collections.abc import Iterator

import httpx

from app.llm.base import LLMError


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, api_key: str | None, timeout: float = 60.0, temperature: float = 0.2):
        if not api_key:
            raise LLMError("RESOLVEAI_LLM_API_KEY is not set. Replace the placeholder in backend/.env.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def _payload(self, system: str, user: str, stream: bool) -> dict:
        return {
            "model": self.model,
            "stream": stream,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }

    def generate(self, system: str, user: str) -> str:
        try:
            response = httpx.post(f"{self.base_url}/chat/completions", json=self._payload(system, user, False),
                                  headers=self._headers, timeout=self.timeout)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
            raise LLMError(f"LLM request failed: {error}") from error

    def stream(self, system: str, user: str) -> Iterator[str]:
        try:
            with httpx.stream("POST", f"{self.base_url}/chat/completions", json=self._payload(system, user, True),
                              headers=self._headers, timeout=self.timeout) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    delta = json.loads(data)["choices"][0].get("delta", {})
                    if content := delta.get("content"):
                        yield content
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
            raise LLMError(f"LLM stream failed: {error}") from error

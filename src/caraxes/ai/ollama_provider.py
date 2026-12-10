"""Async Ollama adapter using its local HTTP chat API."""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from caraxes.ai.exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from caraxes.ai.messages import ChatMessage, ProviderReply
from caraxes.config import Settings


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = settings.ollama_model
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.ollama_base_url,
            timeout=settings.provider_timeout_seconds,
        )

    async def is_available(self) -> bool:
        try:
            response = await self._client.get("/api/tags")
            if not response.is_success:
                return False
            data = response.json()
            return any(
                item.get("name", item.get("model")) == self.model
                for item in data.get("models", [])
                if isinstance(item, dict)
            )
        except httpx.TimeoutException:
            return False
        except httpx.HTTPError:
            return False
        except (TypeError, ValueError):
            return False

    async def generate(self, messages: Sequence[ChatMessage]) -> ProviderReply:
        payload = {
            "model": self.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "stream": False,
        }
        try:
            response = await self._client.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Ollama request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            self._raise_for_status(exc.response.status_code)
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError("Ollama could not be reached.") from exc
        except ValueError as exc:
            raise ProviderRequestError("Ollama returned invalid JSON.") from exc

        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderRequestError("Ollama returned an invalid chat response.") from exc
        if not isinstance(text, str) or not text.strip():
            raise ProviderRequestError("Ollama returned an empty chat response.")
        return ProviderReply(text=text, model=self.model)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @staticmethod
    def _raise_for_status(status_code: int) -> None:
        if status_code in {401, 403}:
            raise ProviderAuthenticationError("Ollama rejected the request.")
        if status_code == 429:
            raise ProviderRateLimitError("Ollama is rate limited.")
        if status_code >= 500:
            raise ProviderUnavailableError("Ollama service is unavailable.")
        raise ProviderRequestError("Ollama rejected the chat request.")

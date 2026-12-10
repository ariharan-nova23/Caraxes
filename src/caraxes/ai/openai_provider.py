"""Async OpenAI adapter using the official OpenAI Python SDK."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

from caraxes.ai.exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from caraxes.ai.messages import ChatMessage, ProviderReply
from caraxes.config import Settings


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
    ) -> None:
        self.model = settings.openai_model
        self._client = client
        if self._client is None and settings.openai_api_key:
            self._client = AsyncOpenAI(
                api_key=settings.openai_api_key,
                timeout=settings.provider_timeout_seconds,
                max_retries=0,
            )

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    async def is_available(self) -> bool:
        if self._client is None:
            return False
        try:
            models = await self._client.models.list()
            return any(model.id == self.model for model in models.data)
        except AuthenticationError as exc:
            raise ProviderAuthenticationError("OpenAI authentication failed.") from exc
        except RateLimitError as exc:
            raise ProviderRateLimitError("OpenAI rate limit was reached.") from exc
        except APITimeoutError as exc:
            raise ProviderTimeoutError("OpenAI availability check timed out.") from exc
        except APIConnectionError as exc:
            raise ProviderUnavailableError("OpenAI could not be reached.") from exc
        except APIStatusError as exc:
            if exc.status_code >= 500:
                raise ProviderUnavailableError("OpenAI service is unavailable.") from exc
            raise ProviderRequestError("OpenAI availability check failed.") from exc

    async def generate(self, messages: Sequence[ChatMessage]) -> ProviderReply:
        if self._client is None:
            raise ProviderUnavailableError("OPENAI_API_KEY is not configured.")
        try:
            completion = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": message.role, "content": message.content}
                    for message in messages
                ],
            )
        except AuthenticationError as exc:
            raise ProviderAuthenticationError("OpenAI authentication failed.") from exc
        except RateLimitError as exc:
            raise ProviderRateLimitError("OpenAI rate limit was reached.") from exc
        except APITimeoutError as exc:
            raise ProviderTimeoutError("OpenAI request timed out.") from exc
        except APIConnectionError as exc:
            raise ProviderUnavailableError("OpenAI could not be reached.") from exc
        except APIStatusError as exc:
            if exc.status_code >= 500:
                raise ProviderUnavailableError("OpenAI service is unavailable.") from exc
            raise ProviderRequestError("OpenAI rejected the chat request.") from exc

        try:
            text = completion.choices[0].message.content
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ProviderRequestError("OpenAI returned an invalid chat response.") from exc
        if not isinstance(text, str) or not text.strip():
            raise ProviderRequestError("OpenAI returned an empty chat response.")
        return ProviderReply(text=text, model=self.model)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()

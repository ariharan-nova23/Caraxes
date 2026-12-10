import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from caraxes.ai.exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from caraxes.ai.messages import ChatMessage
from caraxes.ai.openai_provider import OpenAIProvider
from caraxes.config import Settings


def _client(*, model_ids=("gpt-4o-mini",), content="Hello from cloud AI"):
    return SimpleNamespace(
        models=SimpleNamespace(
            list=AsyncMock(
                return_value=SimpleNamespace(
                    data=[SimpleNamespace(id=model_id) for model_id in model_ids]
                )
            )
        ),
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(
                    return_value=SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content=content)
                            )
                        ]
                    )
                )
            )
        ),
        close=AsyncMock(),
    )


def test_openai_availability_and_generation_use_configured_model_and_context():
    async def run():
        client = _client()
        settings = Settings(openai_api_key="test-key")
        provider = OpenAIProvider(settings, client=client)

        assert await provider.is_available()
        reply = await provider.generate(
            [
                ChatMessage("system", "Be concise."),
                ChatMessage("user", "Hello"),
            ]
        )

        assert reply.text == "Hello from cloud AI"
        assert reply.model == "gpt-4o-mini"
        call = client.chat.completions.create.await_args.kwargs
        assert call["model"] == "gpt-4o-mini"
        assert call["messages"][0] == {"role": "system", "content": "Be concise."}

    asyncio.run(run())


def test_openai_provider_without_key_is_unavailable_without_sdk_call():
    async def run():
        provider = OpenAIProvider(Settings())
        assert not await provider.is_available()
        with pytest.raises(ProviderUnavailableError, match="OPENAI_API_KEY"):
            await provider.generate([ChatMessage("user", "hello")])

    asyncio.run(run())


def test_openai_authentication_error_is_sanitized():
    async def run():
        client = _client()
        response = httpx.Response(
            401,
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        client.chat.completions.create.side_effect = AuthenticationError(
            "secret detail",
            response=response,
            body={"prompt": "private content"},
        )
        provider = OpenAIProvider(
            Settings(openai_api_key="test-key"),
            client=client,
        )

        with pytest.raises(ProviderAuthenticationError) as error:
            await provider.generate([ChatMessage("user", "private content")])
        assert "private content" not in str(error.value)
        assert "secret detail" not in str(error.value)

    asyncio.run(run())


def test_openai_availability_checks_configured_model():
    async def run():
        provider = OpenAIProvider(
            Settings(openai_api_key="test-key"),
            client=_client(model_ids=("another-model",)),
        )
        assert not await provider.is_available()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("sdk_error", "provider_error"),
    [
        (
            APITimeoutError(
                request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            ),
            ProviderTimeoutError,
        ),
        (
            APIConnectionError(
                message="private prompt contents",
                request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
            ),
            ProviderUnavailableError,
        ),
        (
            RateLimitError(
                "private prompt contents",
                response=httpx.Response(
                    429,
                    request=httpx.Request(
                        "POST", "https://api.openai.com/v1/chat/completions"
                    ),
                ),
                body={"prompt": "private prompt contents"},
            ),
            ProviderRateLimitError,
        ),
    ],
)
def test_openai_translates_timeout_network_and_rate_limit_errors(
    sdk_error, provider_error
):
    async def run():
        client = _client()
        client.chat.completions.create.side_effect = sdk_error
        provider = OpenAIProvider(
            Settings(openai_api_key="test-key"),
            client=client,
        )

        with pytest.raises(provider_error) as error:
            await provider.generate(
                [ChatMessage("user", "private prompt contents")]
            )
        assert "private prompt contents" not in str(error.value)

    asyncio.run(run())

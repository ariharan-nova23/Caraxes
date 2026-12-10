import asyncio

import httpx
import pytest

from caraxes.ai.exceptions import ProviderRequestError, ProviderTimeoutError
from caraxes.ai.messages import ChatMessage
from caraxes.ai.ollama_provider import OllamaProvider
from caraxes.config import Settings


def test_ollama_generate_sends_context_and_returns_normalized_response():
    async def run():
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(
                200,
                json={"message": {"content": "Hello from local AI"}},
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://localhost:11434",
        )
        provider = OllamaProvider(Settings(), client=client)
        messages = [
            ChatMessage("system", "Be concise."),
            ChatMessage("user", "Hello"),
        ]
        reply = await provider.generate(messages)
        await client.aclose()

        assert reply.text == "Hello from local AI"
        assert reply.model == "qwen2.5:3b"
        assert requests[0].url.path == "/api/chat"
        assert requests[0].read()  # The request carries the message history.
        assert b'"role":"system"' in requests[0].content

    asyncio.run(run())


def test_ollama_availability_uses_local_tags_endpoint():
    async def run():
        async def handler(request):
            assert request.url.path == "/api/tags"
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5:3b"}]},
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://localhost:11434",
        )
        provider = OllamaProvider(Settings(), client=client)
        available = await provider.is_available()
        await client.aclose()
        assert available

    asyncio.run(run())


def test_ollama_availability_requires_configured_model():
    async def run():
        async def handler(request):
            return httpx.Response(
                200,
                json={"models": [{"name": "different-model"}]},
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://localhost:11434",
        )
        provider = OllamaProvider(Settings(), client=client)
        assert not await provider.is_available()
        await client.aclose()

    asyncio.run(run())


def test_ollama_unavailable_and_timeout_are_reported():
    async def run():
        async def unavailable_handler(request):
            return httpx.Response(503)

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(unavailable_handler),
            base_url="http://localhost:11434",
        )
        provider = OllamaProvider(Settings(), client=client)
        assert not await provider.is_available()
        await client.aclose()

        async def timeout_handler(request):
            raise httpx.ReadTimeout("private prompt must not be surfaced", request=request)

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(timeout_handler),
            base_url="http://localhost:11434",
        )
        provider = OllamaProvider(Settings(), client=client)
        with pytest.raises(ProviderTimeoutError) as error:
            await provider.generate([ChatMessage("user", "private prompt")])
        assert "private prompt" not in str(error.value)
        await client.aclose()

    asyncio.run(run())


def test_ollama_rejects_malformed_response():
    async def run():
        async def handler(request):
            return httpx.Response(200, json={"unexpected": "shape"})

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://localhost:11434",
        )
        provider = OllamaProvider(Settings(), client=client)
        with pytest.raises(ProviderRequestError, match="invalid chat response"):
            await provider.generate([ChatMessage("user", "hello")])
        await client.aclose()

    asyncio.run(run())

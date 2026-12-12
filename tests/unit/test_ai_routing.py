import asyncio

from caraxes.ai.exceptions import ProviderUnavailableError
from caraxes.ai.messages import ChatMessage, ProviderReply
from caraxes.ai.routing import AIRouter
from caraxes.config import RoutingPreference, Settings


class FakeProvider:
    def __init__(
        self,
        name,
        model,
        *,
        available=True,
        error=None,
        text=None,
    ):
        self.name = name
        self.model = model
        self.available = available
        self.error = error
        self.text = text or f"reply from {name}"
        self.calls = []

    async def is_available(self):
        return self.available

    async def generate(self, messages):
        self.calls.append(tuple(messages))
        if self.error is not None:
            raise self.error
        return ProviderReply(self.text, self.model)


def _router(*, local=None, cloud=None, settings=None):
    local = local or FakeProvider("ollama", "local-model")
    cloud = cloud or FakeProvider("openai", "cloud-model")
    return AIRouter(settings or Settings(), local, cloud), local, cloud


def test_ordinary_conversation_routes_local_without_logging_prompt(caplog):
    caplog.set_level("INFO", logger="caraxes.ai.routing")

    async def run():
        router, local, cloud = _router()
        prompt = "My private phrase: blue-heron-849."
        response = await router.respond([ChatMessage("user", prompt)])
        assert response.success
        assert response.provider == "ollama"
        assert response.model == "local-model"
        assert local.calls
        assert not cloud.calls
        assert "ollama" in caplog.text
        assert "reason=privacy_local" in caplog.text
        assert prompt not in caplog.text

    asyncio.run(run())


def test_complex_and_programming_requests_route_cloud():
    async def run():
        router, local, cloud = _router()
        response = await router.respond(
            [ChatMessage("user", "Please debug this Python traceback and find the root cause.")]
        )
        assert response.success
        assert response.provider == "openai"
        assert cloud.calls
        assert not local.calls

    asyncio.run(run())


def test_sensitive_request_stays_local_even_when_complex_or_cloud_preferred():
    async def run():
        router, local, cloud = _router(
            settings=Settings(routing_preference=RoutingPreference.CLOUD)
        )
        response = await router.respond(
            [
                ChatMessage(
                    "user",
                    "Analyze this confidential medical record and password: hunter2",
                )
            ]
        )
        assert response.success
        assert response.provider == "ollama"
        assert not cloud.calls
        assert "privacy" in response.routing_reason.lower()

    asyncio.run(run())


def test_sensitive_request_is_not_sent_to_cloud_when_local_is_down():
    async def run():
        router, _, cloud = _router(
            local=FakeProvider("ollama", "local-model", available=False)
        )
        response = await router.respond(
            [ChatMessage("user", "My email is person@example.com. Can you help?")]
        )
        assert not response.success
        assert response.provider == "ollama"
        assert response.model == "local-model"
        assert "not sent to a cloud provider" in response.error
        assert not cloud.calls

    asyncio.run(run())


def test_sensitive_cloud_processing_requires_explicit_permission():
    async def run():
        router, local, cloud = _router(
            settings=Settings(routing_preference=RoutingPreference.CLOUD)
        )
        response = await router.respond(
            [ChatMessage("user", "Review my private financial details.")],
            allow_sensitive_cloud=True,
        )
        assert response.provider == "openai"
        assert cloud.calls
        assert not local.calls

    asyncio.run(run())


def test_local_failure_falls_back_to_cloud_for_non_sensitive_content():
    async def run():
        router, _, cloud = _router(
            local=FakeProvider(
                "ollama",
                "local-model",
                error=ProviderUnavailableError("offline"),
            )
        )
        response = await router.respond(
            [ChatMessage("user", "Hello, please explain a simple idea.")]
        )
        assert response.success
        assert response.provider == "openai"
        assert "alternate provider" in response.routing_reason
        assert cloud.calls

    asyncio.run(run())


def test_cloud_failure_falls_back_to_local():
    async def run():
        router, local, _ = _router(
            cloud=FakeProvider(
                "openai",
                "cloud-model",
                error=ProviderUnavailableError("offline"),
            )
        )
        response = await router.respond(
            [ChatMessage("user", "Debug this advanced Python application.")]
        )
        assert response.success
        assert response.provider == "ollama"
        assert local.calls

    asyncio.run(run())


def test_local_only_request_does_not_fall_back_to_cloud_when_local_is_down():
    async def run():
        router, _, cloud = _router(
            local=FakeProvider("ollama", "local-model", available=False)
        )
        response = await router.respond(
            [ChatMessage("user", "Debug this complex Python traceback.")],
            preference=RoutingPreference.LOCAL,
            allow_cloud=False,
        )
        assert not response.success
        assert "No AI provider" not in response.error
        assert "unavailable" in response.error.lower() or "on-device" in response.error.lower()
        assert not cloud.calls

    asyncio.run(run())


def test_past_private_context_also_prevents_cloud_routing():
    async def run():
        router, local, cloud = _router()
        response = await router.respond(
            [
                ChatMessage("user", "My bank account is private."),
                ChatMessage("assistant", "Understood."),
                ChatMessage("user", "Now debug this complex Python code."),
            ]
        )
        assert response.provider == "ollama"
        assert local.calls
        assert not cloud.calls

    asyncio.run(run())


def test_invalid_message_sequence_is_rejected():
    async def run():
        router, _, _ = _router()
        try:
            await router.respond([ChatMessage("assistant", "not a user turn")])
        except ValueError as exc:
            assert "last message must be a user" in str(exc)
        else:
            raise AssertionError("Expected invalid message sequence to be rejected")

    asyncio.run(run())

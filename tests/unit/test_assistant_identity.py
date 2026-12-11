import asyncio
import json

from caraxes.ai.conversation import CARAXES_SYSTEM_INSTRUCTION, ConversationManager
from caraxes.ai.exceptions import ProviderUnavailableError
from caraxes.ai.messages import ProviderReply
from caraxes.ai.routing import AIRouter
from caraxes.config import Settings


class IdentityAwareMockProvider:
    def __init__(self, name, model):
        self.name = name
        self.model = model
        self.calls = []

    async def is_available(self):
        return True

    async def generate(self, messages):
        self.calls.append(tuple(messages))
        runtime = next(
            message.content.split(":", 1)[1].strip()
            for message in messages
            if message.role == "system"
            and message.content.startswith("Trusted runtime identity metadata")
        )
        identity = json.loads(runtime.split("}.", 1)[0] + "}")
        question = messages[-1].content.lower()

        if "your name" in question:
            answer = "I am CARAXES, your personal AI assistant."
        elif "ollama" in question:
            answer = (
                f"My primary local engine is {identity['primary_local_engine']}."
            )
        elif "model" in question:
            answer = (
                f"This response uses {identity['active_model_display_name']} "
                f"({identity['active_model']}) through "
                f"{identity['active_provider']}."
            )
        else:
            answer = f"This response executes {identity['execution']}."
        return ProviderReply(answer, self.model)


def _conversation(ollama_model="qwen2.5:3b"):
    settings = Settings(
        ollama_model=ollama_model,
        openai_model="gpt-test",
        openai_api_key="test-key-not-for-prompts",
    )
    local = IdentityAwareMockProvider("ollama", ollama_model)
    cloud = IdentityAwareMockProvider("openai", "gpt-test")
    router = AIRouter(settings, local, cloud)
    return ConversationManager(router, settings), local, cloud


def test_assistant_identifies_as_caraxes():
    async def run():
        conversation, _, _ = _conversation()
        response = await conversation.send("What is your name?")
        assert response.success
        assert "CARAXES" in response.text
        assert "personal AI assistant" in response.text
        assert "You are CARAXES" in CARAXES_SYSTEM_INSTRUCTION

    asyncio.run(run())


def test_assistant_identifies_configured_qwen_model_and_ollama():
    async def run():
        conversation, local, cloud = _conversation()
        response = await conversation.send("Which AI model powers you?")
        assert response.success
        assert response.provider == "ollama"
        assert response.model == "qwen2.5:3b"
        assert "Qwen 2.5 3B" in response.text
        assert "qwen2.5:3b" in response.text
        assert "ollama" in response.text
        assert local.calls
        assert not cloud.calls
        assert "primary_local_engine" in local.calls[0][1].content

    asyncio.run(run())


def test_assistant_confirms_ollama_as_primary_local_engine():
    async def run():
        conversation, _, _ = _conversation()
        response = await conversation.send("Do you use Ollama?")
        assert response.success
        assert "ollama" in response.text.lower()

    asyncio.run(run())


def test_local_identity_reports_execution_on_user_computer():
    async def run():
        conversation, local, cloud = _conversation()
        response = await conversation.send("Where does this response execute?")
        assert response.success
        assert response.provider == "ollama"
        assert "on this computer" in response.text
        identity = next(
            message.content
            for message in local.calls[0]
            if message.role == "system"
            and message.content.startswith("Trusted runtime identity metadata")
        )
        assert '"execution": "on this computer"' in identity
        assert not cloud.calls

    asyncio.run(run())


def test_identity_follows_a_changed_local_model_setting():
    async def run():
        conversation, _, _ = _conversation(ollama_model="llama3.2:3b")
        response = await conversation.send("Which model are you using?")
        assert response.success
        assert response.model == "llama3.2:3b"
        assert "llama3.2:3b" in response.text
        assert "Qwen 2.5 3B" not in response.text
        assert "qwen2.5:3b" not in response.text

    asyncio.run(run())


def test_identity_distinguishes_local_and_cloud_execution():
    async def run():
        conversation, local, cloud = _conversation()
        response = await conversation.send(
            "Analyze this complex Python architecture and explain your cloud execution."
        )
        assert response.success
        assert response.provider == "openai"
        assert response.model == "gpt-test"
        assert "through a cloud API" in response.text
        assert "on this computer" not in response.text
        runtime = next(
            message.content
            for message in cloud.calls[0]
            if message.role == "system"
            and message.content.startswith("Trusted runtime identity metadata")
        )
        identity = json.loads(runtime.split(":", 1)[1].split("}.", 1)[0] + "}")
        assert identity["primary_local_engine"] == "ollama"
        assert identity["active_provider"] == "openai"
        assert "test-key-not-for-prompts" not in runtime
        assert not local.calls

    asyncio.run(run())


def test_fallback_identity_matches_cloud_provider_that_handles_response():
    class UnavailableAfterCheck(IdentityAwareMockProvider):
        async def generate(self, messages):
            raise ProviderUnavailableError("local model unavailable")

    async def run():
        settings = Settings(ollama_model="qwen2.5:3b", openai_model="gpt-test")
        local = UnavailableAfterCheck("ollama", "qwen2.5:3b")
        cloud = IdentityAwareMockProvider("openai", "gpt-test")
        conversation = ConversationManager(
            AIRouter(settings, local, cloud),
            settings,
        )

        response = await conversation.send("Hello")

        assert response.success
        assert response.provider == "openai"
        assert "through a cloud API" in response.text
        runtime = next(
            message.content
            for message in cloud.calls[0]
            if message.role == "system"
            and message.content.startswith("Trusted runtime identity metadata")
        )
        identity = json.loads(runtime.split(":", 1)[1].split("}.", 1)[0] + "}")
        assert identity["primary_local_engine"] == "ollama"
        assert identity["primary_local_model"] == "qwen2.5:3b"
        assert identity["active_provider"] == "openai"
        assert identity["execution"] == "through a cloud API"

    asyncio.run(run())


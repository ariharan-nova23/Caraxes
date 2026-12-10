import asyncio

import pytest

from caraxes.ai.conversation import CARAXES_SYSTEM_INSTRUCTION, ConversationManager
from caraxes.ai.exceptions import ConversationInputError
from caraxes.ai.messages import AIResponse, ChatMessage
from caraxes.config import Settings


class FakeRouter:
    def __init__(self, *, success=True):
        self.calls = []
        self.success = success

    async def respond(self, messages, **kwargs):
        self.calls.append((tuple(messages), kwargs))
        return AIResponse(
            text="Caraxes reply",
            provider="ollama",
            model="local-model",
            routing_reason="local",
            success=self.success,
            error=None if self.success else "unavailable",
        )


def test_conversation_includes_system_instruction_and_keeps_history_in_memory():
    async def run():
        router = FakeRouter()
        conversation = ConversationManager(router, Settings())

        first = await conversation.send("Hello")
        second = await conversation.send("What did I just say?")

        assert first.success and second.success
        first_messages = router.calls[0][0]
        assert first_messages[0] == ChatMessage("system", CARAXES_SYSTEM_INSTRUCTION)
        second_messages = router.calls[1][0]
        assert [message.role for message in second_messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert len(conversation.history) == 4

    asyncio.run(run())


def test_conversation_bounds_history_and_reset_clears_it():
    async def run():
        router = FakeRouter()
        conversation = ConversationManager(
            router,
            Settings(max_history_messages=2),
        )
        await conversation.send("First turn")
        await conversation.send("Second turn")

        assert len(conversation.history) == 2
        assert conversation.history[0].content == "Second turn"
        assert router.calls[-1][0][-1].content == "Second turn"
        conversation.reset()
        assert conversation.history == ()

    asyncio.run(run())


def test_failed_response_is_not_added_to_history():
    async def run():
        conversation = ConversationManager(FakeRouter(success=False), Settings())
        response = await conversation.send("Try this")
        assert not response.success
        assert conversation.history == ()

    asyncio.run(run())


def test_message_that_cannot_fit_context_is_rejected():
    async def run():
        system_instruction = "Caraxes."
        router = FakeRouter()
        conversation = ConversationManager(
            router,
            Settings(max_context_chars=32),
            system_instruction=system_instruction,
        )
        with pytest.raises(ConversationInputError):
            await conversation.send("x" * 40)
        assert not router.calls

    asyncio.run(run())


def test_invalid_message_is_rejected():
    async def run():
        conversation = ConversationManager(FakeRouter(), Settings())
        with pytest.raises(ValueError):
            await conversation.send("  ")

    asyncio.run(run())

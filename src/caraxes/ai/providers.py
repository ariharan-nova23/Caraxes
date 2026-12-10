"""Provider protocol used by routing and conversation services."""

from typing import Protocol, Sequence

from caraxes.ai.messages import ChatMessage, ProviderReply


class AIProvider(Protocol):
    name: str
    model: str

    async def is_available(self) -> bool:
        """Return whether this provider can currently serve its configured model."""

    async def generate(self, messages: Sequence[ChatMessage]) -> ProviderReply:
        """Generate a reply from validated, provider-neutral messages."""

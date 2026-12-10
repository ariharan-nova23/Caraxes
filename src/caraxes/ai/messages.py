"""Shared, provider-neutral conversation and response data types."""

from dataclasses import dataclass
from typing import Literal

MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: MessageRole
    content: str

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant"}:
            raise ValueError("Message role must be system, user, or assistant.")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("Message content must not be empty.")


@dataclass(frozen=True, slots=True)
class ProviderReply:
    text: str
    model: str


@dataclass(frozen=True, slots=True)
class AIResponse:
    text: str
    provider: str | None
    model: str | None
    routing_reason: str
    success: bool
    error: str | None = None


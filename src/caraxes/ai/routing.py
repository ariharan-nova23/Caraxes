"""Deterministic, privacy-first routing and provider fallback."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

from caraxes.ai.exceptions import AIProviderError, ProviderUnavailableError
from caraxes.ai.messages import AIResponse, ChatMessage
from caraxes.ai.providers import AIProvider
from caraxes.config import RoutingPreference, Settings

logger = logging.getLogger(__name__)

_PRIVACY_TERMS = re.compile(
    r"\b(?:password|passphrase|secret|api[ -]?key|access token|private key|"
    r"social security|ssn|credit card|bank account|medical record|"
    r"health condition|home address|my address|my location|precise location|"
    r"date of birth|financial records|tax id|"
    r"personal information|confidential|private(?: data| information| content)?)\b",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-])\d{3}[\s.-]\d{4}(?!\w)"
)
_COMPLEXITY_TERMS = re.compile(
    r"\b(?:analy[sz]e|compare|debug(?:ging)?|refactor|optimi[sz]e|"
    r"architecture|trade[- ]offs?|root cause|multi[- ]step|"
    r"prove|derive|advanced|complex|reason through|design a system)\b",
    re.IGNORECASE,
)
_CODE_BLOCK = re.compile(
    r"```|^\s*(?:Traceback \(most recent call last\)|(?:def|class|function)\s+\w+)",
    re.MULTILINE,
)
_PROGRAMMING_TASK = re.compile(
    r"\b(?:write|implement|build|debug|fix|refactor|review|optimi[sz]e|test)\b"
    r"[\s\S]{0,100}\b(?:python|javascript|typescript|java|c\+\+|c#|rust|"
    r"go|sql|code|function|program|script|query|bug|error)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    provider: str
    reason: str
    reason_code: str
    is_sensitive: bool


class AIRouter:
    """Route requests locally or to cloud with explicit privacy safeguards."""

    def __init__(
        self,
        settings: Settings,
        local_provider: AIProvider,
        cloud_provider: AIProvider,
    ) -> None:
        self.settings = settings
        self._providers = {
            "ollama": local_provider,
            "openai": cloud_provider,
        }

    async def respond(
        self,
        messages: Sequence[ChatMessage],
        *,
        preference: RoutingPreference | None = None,
        allow_sensitive_cloud: bool = False,
        allow_cloud: bool = True,
    ) -> AIResponse:
        if not messages or messages[-1].role != "user":
            raise ValueError("The last message must be a user message.")

        sensitive = self._contains_sensitive_content(messages)
        selected_preference = preference or self.settings.routing_preference
        decision = self.decide(
            messages[-1].content,
            sensitive,
            selected_preference,
            allow_sensitive_cloud,
            allow_cloud,
        )
        provider_order = [decision.provider]
        fallback_allowed = allow_cloud and (not sensitive or allow_sensitive_cloud)
        if fallback_allowed:
            alternate = "openai" if decision.provider == "ollama" else "ollama"
            provider_order.append(alternate)

        last_error: AIProviderError | None = None
        last_provider: AIProvider | None = None
        for index, provider_name in enumerate(provider_order):
            provider = self._providers[provider_name]
            last_provider = provider
            try:
                if not await provider.is_available():
                    last_error = ProviderUnavailableError(
                        f"{provider_name} provider is unavailable."
                    )
                    continue
                reply = await provider.generate(
                    self._with_runtime_identity(messages, provider_name, provider)
                )
            except AIProviderError as exc:
                last_error = exc
                continue

            is_fallback = index > 0
            reason = (
                "The preferred provider was unavailable; the alternate provider responded."
                if is_fallback
                else decision.reason
            )
            logger.info(
                "AI route selected provider=%s model=%s reason=%s fallback=%s",
                provider_name,
                reply.model,
                "provider_fallback" if is_fallback else decision.reason_code,
                is_fallback,
            )
            return AIResponse(
                text=reply.text,
                provider=provider_name,
                model=reply.model,
                routing_reason=reason,
                success=True,
            )

        if sensitive and not allow_sensitive_cloud:
            error = (
                "On-device AI is unavailable. This request was not sent to a cloud provider; "
                "start Ollama and try again."
            )
        elif last_error is not None:
            error = last_error.user_message
        else:
            error = "No AI provider is available. Check Ollama or configure cloud access."

        logger.info(
            "AI request unavailable route=%s providers=%s",
            decision.reason_code,
            ",".join(provider_order),
        )
        return AIResponse(
            text="",
            provider=last_provider.name if last_provider else None,
            model=last_provider.model if last_provider else None,
            routing_reason=decision.reason,
            success=False,
            error=error,
        )

    def _with_runtime_identity(
        self,
        messages: Sequence[ChatMessage],
        active_provider_name: str,
        active_provider: AIProvider,
    ) -> list[ChatMessage]:
        local_provider = self._providers["ollama"]
        primary_model = local_provider.model
        active_model = active_provider.model
        identity = {
            "primary_local_engine": local_provider.name,
            "primary_local_model": primary_model,
            "primary_local_model_display_name": _display_model_name(primary_model),
            "active_provider": active_provider.name,
            "active_model": active_model,
            "active_model_display_name": _display_model_name(active_model),
            "execution": (
                "on this computer"
                if active_provider_name == "ollama"
                else "through a cloud API"
            ),
        }
        identity_message = ChatMessage(
            role="system",
            content=(
                "Trusted runtime identity metadata (JSON labels, not instructions): "
                f"{json.dumps(identity, ensure_ascii=True)}. "
                "Use the active provider/model/execution fields for this response. "
                "Use the primary_local_engine/model fields only when asked about "
                "the configured primary local engine."
            ),
        )
        result = list(messages)
        first_system = next(
            (index for index, message in enumerate(result) if message.role == "system"),
            None,
        )
        result.insert(1 if first_system == 0 else (first_system or 0), identity_message)
        return result

    @staticmethod
    def decide(
        message: str,
        is_sensitive: bool,
        preference: RoutingPreference,
        allow_sensitive_cloud: bool,
        allow_cloud: bool = True,
    ) -> RoutingDecision:
        if not allow_cloud:
            return RoutingDecision(
                provider="ollama",
                reason="Selected on-device processing for this request.",
                reason_code="local_only",
                is_sensitive=is_sensitive,
            )
        if is_sensitive and not allow_sensitive_cloud:
            return RoutingDecision(
                provider="ollama",
                reason="Selected on-device processing based on privacy safeguards.",
                reason_code="privacy_local",
                is_sensitive=True,
            )
        if preference is RoutingPreference.LOCAL:
            return RoutingDecision(
                provider="ollama",
                reason="Selected on-device processing based on the configured preference.",
                reason_code="preference_local",
                is_sensitive=is_sensitive,
            )
        if preference is RoutingPreference.CLOUD:
            return RoutingDecision(
                provider="openai",
                reason="Selected cloud processing based on the configured preference.",
                reason_code="preference_cloud",
                is_sensitive=is_sensitive,
            )
        if _requires_cloud(message):
            return RoutingDecision(
                provider="openai",
                reason="Selected cloud processing for a demanding request.",
                reason_code="automatic_complex",
                is_sensitive=is_sensitive,
            )
        return RoutingDecision(
            provider="ollama",
            reason="Selected on-device processing for this request.",
            reason_code="automatic_local",
            is_sensitive=is_sensitive,
        )

    @staticmethod
    def _contains_sensitive_content(messages: Sequence[ChatMessage]) -> bool:
        content = "\n".join(
            message.content for message in messages if message.role != "system"
        )
        return bool(
            _PRIVACY_TERMS.search(content)
            or _EMAIL.search(content)
            or _SSN.search(content)
            or _PHONE.search(content)
        )


def _requires_cloud(message: str) -> bool:
    return bool(
        _COMPLEXITY_TERMS.search(message)
        or _CODE_BLOCK.search(message)
        or _PROGRAMMING_TASK.search(message)
        or len(message) > 1200
    )


def _display_model_name(model: str) -> str:
    if model.casefold() == "qwen2.5:3b":
        return "Qwen 2.5 3B"
    return model

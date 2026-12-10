"""Validated environment-backed settings for the Caraxes AI engine."""

from __future__ import annotations

import ipaddress
import math
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

from dotenv import dotenv_values


class InvalidConfigurationError(ValueError):
    """Raised when application configuration is missing or invalid."""


class RoutingPreference(str, Enum):
    AUTOMATIC = "automatic"
    LOCAL = "local"
    CLOUD = "cloud"


def _validate_local_endpoint(value: str) -> str:
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        is_loopback = hostname == "localhost" or (
            hostname is not None and ipaddress.ip_address(hostname).is_loopback
        )
        port = parsed.port
    except ValueError as exc:
        raise InvalidConfigurationError(
            "OLLAMA_BASE_URL must be a valid loopback HTTP(S) URL."
        ) from exc

    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or not is_loopback
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise InvalidConfigurationError(
            "OLLAMA_BASE_URL must use HTTP(S) and point to localhost or a loopback IP."
        )

    if port is not None and not 1 <= port <= 65535:
        raise InvalidConfigurationError("OLLAMA_BASE_URL contains an invalid port.")
    return value.rstrip("/")


def _positive_number(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise InvalidConfigurationError(f"{name} must be a positive number.") from exc
    if not 0 < value < float("inf"):
        raise InvalidConfigurationError(f"{name} must be a positive number.")
    return value


def _positive_integer(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise InvalidConfigurationError(f"{name} must be a positive integer.") from exc
    if value <= 0:
        raise InvalidConfigurationError(f"{name} must be a positive integer.")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated settings; API credentials are kept out of repr output."""

    routing_preference: RoutingPreference = RoutingPreference.AUTOMATIC
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    provider_timeout_seconds: float = 30.0
    max_history_messages: int = 20
    max_context_chars: int = 24000

    def __post_init__(self) -> None:
        if isinstance(self.routing_preference, str):
            try:
                object.__setattr__(
                    self,
                    "routing_preference",
                    RoutingPreference(self.routing_preference.strip().lower()),
                )
            except ValueError as exc:
                allowed = ", ".join(item.value for item in RoutingPreference)
                raise InvalidConfigurationError(
                    f"CARAXES_ROUTING_PREFERENCE must be one of: {allowed}."
                ) from exc
        elif not isinstance(self.routing_preference, RoutingPreference):
            raise InvalidConfigurationError("Routing preference is invalid.")

        object.__setattr__(
            self, "ollama_base_url", _validate_local_endpoint(self.ollama_base_url)
        )
        if not self.ollama_model.strip():
            raise InvalidConfigurationError("OLLAMA_MODEL must not be empty.")
        if not self.openai_model.strip():
            raise InvalidConfigurationError("OPENAI_MODEL must not be empty.")
        if (
            not math.isfinite(self.provider_timeout_seconds)
            or self.provider_timeout_seconds <= 0
        ):
            raise InvalidConfigurationError(
                "CARAXES_PROVIDER_TIMEOUT_SECONDS must be positive."
            )
        if self.max_history_messages < 2:
            raise InvalidConfigurationError(
                "CARAXES_MAX_HISTORY_MESSAGES must be at least 2."
            )
        if self.max_context_chars <= 0:
            raise InvalidConfigurationError("CARAXES_MAX_CONTEXT_CHARS must be positive.")

    def __repr__(self) -> str:
        return (
            "Settings("
            f"routing_preference={self.routing_preference!r}, "
            f"ollama_base_url={self.ollama_base_url!r}, "
            f"ollama_model={self.ollama_model!r}, "
            f"openai_api_key={'<configured>' if self.openai_api_key else None!r}, "
            f"openai_model={self.openai_model!r}, "
            f"provider_timeout_seconds={self.provider_timeout_seconds!r}, "
            f"max_history_messages={self.max_history_messages!r}, "
            f"max_context_chars={self.max_context_chars!r})"
        )

    @classmethod
    def from_env(
        cls,
        env_file: Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> Settings:
        """Load a `.env` file and process environment; process values win."""
        file_path = env_file
        if file_path is None and environ is None:
            file_path = Path.cwd() / ".env"
        values: dict[str, str] = {}
        if file_path is not None and file_path.is_file():
            values.update(
                {
                    key: value
                    for key, value in dotenv_values(file_path).items()
                    if value is not None
                }
            )
        values.update(dict(os.environ if environ is None else environ))

        try:
            preference = RoutingPreference(
                values.get("CARAXES_ROUTING_PREFERENCE", "automatic").strip().lower()
            )
        except ValueError as exc:
            allowed = ", ".join(item.value for item in RoutingPreference)
            raise InvalidConfigurationError(
                f"CARAXES_ROUTING_PREFERENCE must be one of: {allowed}."
            ) from exc

        model = values.get("OPENAI_MODEL", "gpt-4o-mini").strip()
        if not model:
            raise InvalidConfigurationError("OPENAI_MODEL must not be empty.")

        api_key = values.get("OPENAI_API_KEY", "").strip() or None
        return cls(
            routing_preference=preference,
            ollama_base_url=values.get(
                "OLLAMA_BASE_URL", "http://localhost:11434"
            ).strip(),
            ollama_model=values.get("OLLAMA_MODEL", "qwen2.5:3b").strip(),
            openai_api_key=api_key,
            openai_model=model,
            provider_timeout_seconds=_positive_number(
                values, "CARAXES_PROVIDER_TIMEOUT_SECONDS", 30.0
            ),
            max_history_messages=_positive_integer(
                values, "CARAXES_MAX_HISTORY_MESSAGES", 20
            ),
            max_context_chars=_positive_integer(
                values, "CARAXES_MAX_CONTEXT_CHARS", 24000
            ),
        )

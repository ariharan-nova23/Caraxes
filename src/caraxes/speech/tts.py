"""Offline TTS backend selection and automatic Windows SAPI fallback."""

from __future__ import annotations

import logging
from threading import Lock

import numpy as np

from caraxes.config import Settings, TTSBackend
from caraxes.speech.errors import SpeechError
from caraxes.speech.piper import PiperSynthesizer
from caraxes.speech.protocols import Synthesizer
from caraxes.speech.sapi import WindowsSapiSynthesizer

logger = logging.getLogger(__name__)


class FallbackSynthesizer:
    """Try the primary offline synthesizer first, latching fallback on failure."""

    def __init__(self, primary: Synthesizer, fallback: Synthesizer) -> None:
        self._primary = primary
        self._fallback = fallback
        self._state_lock = Lock()
        self._use_fallback = False

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        with self._state_lock:
            use_fallback = self._use_fallback
        if use_fallback:
            return self._fallback.synthesize(text)

        try:
            return self._primary.synthesize(text)
        except SpeechError as exc:
            cause_name = type(exc.__cause__ or exc).__name__
            with self._state_lock:
                already_switched = self._use_fallback
                self._use_fallback = True
            if not already_switched:
                logger.warning(
                    "Primary offline TTS backend is unavailable (%s); falling back to Windows SAPI.",
                    cause_name,
                )
            return self._fallback.synthesize(text)

    def cancel(self) -> None:
        """Cancel any active synthesis on the primary or fallback backend."""
        for backend in (self._primary, self._fallback):
            cancel = getattr(backend, "cancel", None)
            if callable(cancel):
                cancel()


def create_synthesizer(settings: Settings) -> Synthesizer:
    """Create the configured offline speech synthesizer."""
    if settings.tts_backend is TTSBackend.PIPER:
        return PiperSynthesizer(settings)
    if settings.tts_backend is TTSBackend.SAPI:
        return WindowsSapiSynthesizer(
            timeout_seconds=settings.provider_timeout_seconds,
        )
    return FallbackSynthesizer(
        primary=PiperSynthesizer(settings),
        fallback=WindowsSapiSynthesizer(
            timeout_seconds=settings.provider_timeout_seconds,
        ),
    )

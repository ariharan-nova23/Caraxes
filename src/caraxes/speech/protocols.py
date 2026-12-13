"""Injectable interfaces for microphone, VAD, wake-word, transcription, synthesis, and playback."""

from __future__ import annotations

import threading
from typing import Callable, Protocol

import numpy as np


class Microphone(Protocol):
    def record_until_stopped(self, stop_event: threading.Event) -> np.ndarray:
        """Capture a bounded in-memory mono float audio sample."""


class VoiceActivityDetector(Protocol):
    def speech_probability(self, frame: np.ndarray) -> float:
        """Return speech probability in [0.0, 1.0] for one mono 16 kHz audio frame."""

    def reset(self) -> None:
        """Reset internal VAD state between audio sessions."""


class StreamingMicrophone(Microphone, Protocol):
    def stream_audio(
        self,
        stop_event: threading.Event,
        on_chunk: Callable[[np.ndarray], object],
        *,
        block_size: int = 512,
    ) -> None:
        """Stream bounded mono 16 kHz float32 chunks in memory until stopped."""

    def record_utterance(
        self,
        stop_event: threading.Event,
        *,
        vad: VoiceActivityDetector,
        silence_seconds: float = 1.2,
    ) -> np.ndarray:
        """Capture one bounded spoken command and stop after trailing silence."""


class WakeWordDetector(Protocol):
    def wait_for_wake_word(self, stop_event: threading.Event) -> bool:
        """Wait in memory for the configured wake phrase or stop_event."""


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio locally and return plain text."""


class Synthesizer(Protocol):
    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Generate mono float audio and its sample rate."""


class AudioPlayback(Protocol):
    def play(self, audio: np.ndarray, sample_rate: int) -> None:
        """Play audio and return after playback completes."""

    def stop(self) -> None:
        """Stop the active audio stream."""

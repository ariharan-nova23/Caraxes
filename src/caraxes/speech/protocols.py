"""Injectable interfaces for microphone, transcription, synthesis, and playback."""

from __future__ import annotations

import threading
from typing import Protocol

import numpy as np


class Microphone(Protocol):
    def record_until_stopped(self, stop_event: threading.Event) -> np.ndarray:
        """Capture a bounded in-memory mono float audio sample."""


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

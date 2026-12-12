"""Local voice capture, transcription, and synthesis services."""

from caraxes.speech.errors import (
    MicrophoneUnavailableError,
    SpeechModelUnavailableError,
    SpeechSynthesisError,
    TranscriptionError,
)

__all__ = [
    "MicrophoneUnavailableError",
    "SpeechModelUnavailableError",
    "SpeechSynthesisError",
    "TranscriptionError",
]

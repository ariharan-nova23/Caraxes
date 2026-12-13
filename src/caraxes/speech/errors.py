"""Sanitized errors for local speech services."""


class SpeechError(Exception):
    """Base class for expected local voice failures."""


class MicrophoneUnavailableError(SpeechError):
    """The input device could not be opened or produced audio."""


class SpeechModelUnavailableError(SpeechError):
    """A local speech model is missing or could not be loaded."""


class TranscriptionError(SpeechError):
    """Local audio transcription failed."""


class SpeechSynthesisError(SpeechError):
    """Local speech synthesis or playback failed."""


class WakeWordError(SpeechError):
    """Local wake-word detection failed."""

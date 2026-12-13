"""Local Silero VAD + Faster-Whisper wake-word detection."""

from __future__ import annotations

import logging
import re
import threading

import numpy as np

from caraxes.speech.errors import SpeechError, TranscriptionError, WakeWordError
from caraxes.speech.microphone import RollingAudioBuffer
from caraxes.speech.protocols import (
    StreamingMicrophone,
    Transcriber,
    VoiceActivityDetector,
)
from caraxes.speech.vad import VAD_FRAME_SAMPLES

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Controlled single-token phonetic variants of "caraxes" when immediately preceded by "hey".
_CARAXES_PHONETIC_TOKENS = frozenset(
    {
        "caraxes",
        "caraxis",
        "caraxus",
        "caraxas",
        "caraxys",
        "caraxess",
        "karaxes",
        "karaxis",
        "karaxus",
        "coraxes",
        "coraxis",
        "keraxes",
    }
)
# Split-word transcriptions Whisper can emit for "Caraxes" after "hey".
_CARAXES_SPLIT_PHRASES = (
    ("car", "axes"),
    ("car", "axis"),
)


def normalize_tokens(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens for wake-phrase comparison."""
    return _TOKEN_RE.findall(text.lower())


def matches_wake_phrase(transcript: str, phrase: str = "Hey CARAXES") -> bool:
    """Return True when transcript matches the wake phrase or controlled variants."""
    tokens = normalize_tokens(transcript)
    target = normalize_tokens(phrase)
    if not tokens or not target:
        return False

    if target == ["hey", "caraxes"]:
        for idx, token in enumerate(tokens[:-1]):
            if token != "hey":
                continue
            if tokens[idx + 1] in _CARAXES_PHONETIC_TOKENS:
                return True
            if (
                idx + 2 < len(tokens)
                and (tokens[idx + 1], tokens[idx + 2]) in _CARAXES_SPLIT_PHRASES
            ):
                return True
        return False

    span = len(target)
    if len(tokens) < span:
        return False
    return any(tokens[idx : idx + span] == target for idx in range(len(tokens) - span + 1))


class VadWhisperWakeWordDetector:
    """Two-stage offline wake-word detector gated by Silero VAD."""

    def __init__(
        self,
        microphone: StreamingMicrophone,
        vad: VoiceActivityDetector,
        transcriber: Transcriber,
        *,
        phrase: str = "Hey CARAXES",
        buffer_seconds: float = 2.5,
        vad_threshold: float = 0.5,
        sample_rate: int = 16000,
        min_speech_frames: int = 4,
        trigger_silence_frames: int = 8,
        max_speech_frames: int = 60,
        initial_prompt: str | None = None,
    ) -> None:
        if not phrase.strip():
            raise ValueError("phrase must not be empty.")
        if not 0 < buffer_seconds <= 2.5:
            raise ValueError("buffer_seconds must be > 0 and <= 2.5.")
        if not 0.0 < vad_threshold < 1.0:
            raise ValueError("vad_threshold must be strictly between 0 and 1.")
        if min_speech_frames <= 0 or trigger_silence_frames <= 0 or max_speech_frames <= 0:
            raise ValueError("Frame thresholds must be positive.")

        self._microphone = microphone
        self._vad = vad
        self._transcriber = transcriber
        self._phrase = phrase.strip()
        self._buffer_seconds = buffer_seconds
        self._vad_threshold = vad_threshold
        self._sample_rate = sample_rate
        self._min_speech_frames = min_speech_frames
        self._trigger_silence_frames = trigger_silence_frames
        self._max_speech_frames = max_speech_frames
        self._initial_prompt = initial_prompt or self._default_prompt(self._phrase)

    @staticmethod
    def _default_prompt(phrase: str) -> str:
        tokens = normalize_tokens(phrase)
        if tokens == ["hey", "caraxes"]:
            # Bias proper-noun spelling without priming "Hey" on noise.
            return "CARAXES"
        return phrase

    def wait_for_wake_word(self, stop_event: threading.Event) -> bool:
        """Listen locally in memory until wake phrase matches or stop_event is set."""
        if stop_event.is_set():
            return False

        buffer = RollingAudioBuffer(
            max_seconds=self._buffer_seconds,
            sample_rate=self._sample_rate,
        )
        matched = False
        in_speech = False
        speech_frames = 0
        silence_frames = 0

        def on_chunk(chunk: np.ndarray) -> bool:
            nonlocal matched, in_speech, speech_frames, silence_frames
            if stop_event.is_set():
                return False

            buffer.append(chunk)
            probability = self._vad.speech_probability(chunk)

            if probability >= self._vad_threshold:
                in_speech = True
                speech_frames += 1
                silence_frames = 0
            elif in_speech:
                silence_frames += 1
                if (
                    speech_frames < self._min_speech_frames
                    and silence_frames >= self._trigger_silence_frames
                ):
                    in_speech = False
                    speech_frames = 0
                    silence_frames = 0
                    return True

            should_evaluate = in_speech and (
                (
                    speech_frames >= self._min_speech_frames
                    and silence_frames >= self._trigger_silence_frames
                )
                or speech_frames >= self._max_speech_frames
            )
            if not should_evaluate:
                return True

            audio = buffer.snapshot()
            buffer.clear()
            in_speech = False
            speech_frames = 0
            silence_frames = 0

            transcript = self._transcribe_snippet(audio)
            del audio
            if transcript and matches_wake_phrase(transcript, self._phrase):
                matched = True
                return False
            return True

        self._vad.reset()
        try:
            self._microphone.stream_audio(
                stop_event,
                on_chunk,
                block_size=VAD_FRAME_SAMPLES,
            )
        except SpeechError:
            raise
        except Exception as exc:
            logger.exception("Wake-word listener failed (%s).", type(exc).__name__)
            raise WakeWordError("Local wake-word detection failed.") from exc
        finally:
            buffer.clear()
            self._vad.reset()

        return matched

    def _transcribe_snippet(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        transcribe_phrase = getattr(self._transcriber, "transcribe_phrase", None)
        if callable(transcribe_phrase):
            return str(
                transcribe_phrase(audio, initial_prompt=self._initial_prompt)
            )
        try:
            return self._transcriber.transcribe(audio)
        except TranscriptionError as exc:
            if "No speech was recognized" in str(exc):
                return ""
            raise

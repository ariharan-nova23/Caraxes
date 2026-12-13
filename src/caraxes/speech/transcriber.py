"""Lazy-loaded, local Faster-Whisper transcription."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock

import numpy as np
from faster_whisper import WhisperModel

from caraxes.config import Settings
from caraxes.speech.errors import SpeechModelUnavailableError, TranscriptionError

logger = logging.getLogger(__name__)


class FasterWhisperTranscriber:
    def __init__(self, settings: Settings) -> None:
        self.model_path = settings.whisper_model_path
        self.device = settings.whisper_device
        self.compute_type = settings.whisper_compute_type
        self._model: WhisperModel | None = None
        self._load_lock = Lock()

    def transcribe(self, audio: np.ndarray) -> str:
        text = self._transcribe_audio(audio, vad_filter=True, initial_prompt=None)
        if not text:
            raise TranscriptionError("No speech was recognized. Try speaking more clearly.")
        return text

    def transcribe_phrase(
        self,
        audio: np.ndarray,
        *,
        initial_prompt: str | None = None,
    ) -> str:
        """Transcribe a short in-memory snippet; returns '' if no speech is decoded."""
        return self._transcribe_audio(
            audio,
            vad_filter=False,
            initial_prompt=initial_prompt,
        )

    def _transcribe_audio(
        self,
        audio: np.ndarray,
        *,
        vad_filter: bool,
        initial_prompt: str | None,
    ) -> str:
        if not isinstance(audio, np.ndarray) or audio.size == 0:
            raise TranscriptionError("No audio was available to transcribe.")

        model = self._get_model()
        kwargs: dict[str, object] = {
            "beam_size": 1,
            "vad_filter": vad_filter,
            "without_timestamps": True,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        try:
            segments, _ = model.transcribe(audio, **kwargs)
            return " ".join(segment.text.strip() for segment in segments).strip()
        except (RuntimeError, ValueError, OSError) as exc:
            logger.exception("Local Whisper transcription failed (%s).", type(exc).__name__)
            raise TranscriptionError(
                "Local speech recognition failed. Check the installed model and try again."
            ) from exc

    def _get_model(self) -> WhisperModel:
        with self._load_lock:
            if self._model is not None:
                return self._model
            path = self.model_path
            if path is None or not Path(path).is_dir():
                raise SpeechModelUnavailableError(
                    "The local Faster-Whisper model is not installed. Download the "
                    "base model and set CARAXES_WHISPER_MODEL_PATH."
                )
            try:
                self._model = WhisperModel(
                    str(path),
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=4,
                    num_workers=1,
                )
            except (RuntimeError, ValueError, OSError) as exc:
                raise SpeechModelUnavailableError(
                    "The local Faster-Whisper model could not be loaded."
                ) from exc
            return self._model

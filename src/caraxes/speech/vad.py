"""Local Silero VAD v6 wrapper using the bundled ONNX model."""

from __future__ import annotations

import logging
from threading import Lock

import numpy as np
from faster_whisper.vad import SileroVADModel, get_vad_model

from caraxes.speech.errors import SpeechModelUnavailableError

logger = logging.getLogger(__name__)

VAD_FRAME_SAMPLES = 512
VAD_CONTEXT_SAMPLES = 64
_HIDDEN_SHAPE = (1, 1, 128)


class SileroVadDetector:
    """Stateful streaming Silero VAD scorer for 16 kHz mono float32 frames."""

    def __init__(self) -> None:
        self._model: SileroVADModel | None = None
        self._load_lock = Lock()
        self._state_lock = Lock()
        self._h = np.zeros(_HIDDEN_SHAPE, dtype=np.float32)
        self._c = np.zeros(_HIDDEN_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, VAD_CONTEXT_SAMPLES), dtype=np.float32)

    def speech_probability(self, frame: np.ndarray) -> float:
        """Return speech probability in [0.0, 1.0] for a 16 kHz mono audio frame."""
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return 0.0

        model = self._get_model()
        max_prob = 0.0
        with self._state_lock:
            for start in range(0, samples.size, VAD_FRAME_SAMPLES):
                chunk = samples[start : start + VAD_FRAME_SAMPLES]
                if chunk.size < VAD_FRAME_SAMPLES:
                    padded = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
                    padded[: chunk.size] = chunk
                    chunk = padded
                chunk_2d = chunk.reshape(1, VAD_FRAME_SAMPLES)
                model_input = np.concatenate([self._context, chunk_2d], axis=1)
                try:
                    output, next_h, next_c = model.session.run(
                        None,
                        {"input": model_input, "h": self._h, "c": self._c},
                    )
                except Exception as exc:
                    logger.exception(
                        "Silero VAD inference failed (%s).",
                        type(exc).__name__,
                    )
                    raise SpeechModelUnavailableError(
                        "Local voice activity detection failed."
                    ) from exc
                self._h = next_h
                self._c = next_c
                self._context = chunk_2d[:, -VAD_CONTEXT_SAMPLES:].copy()
                prob = float(np.asarray(output).reshape(-1)[0])
                if prob > max_prob:
                    max_prob = prob
        return max(0.0, min(1.0, max_prob))

    def reset(self) -> None:
        """Reset LSTM hidden states and audio context."""
        with self._state_lock:
            self._h.fill(0.0)
            self._c.fill(0.0)
            self._context.fill(0.0)

    def _get_model(self) -> SileroVADModel:
        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                self._model = get_vad_model()
            except Exception as exc:
                logger.exception(
                    "Failed to load bundled Silero VAD model (%s).",
                    type(exc).__name__,
                )
                raise SpeechModelUnavailableError(
                    "The local voice activity detection model could not be loaded."
                ) from exc
            return self._model

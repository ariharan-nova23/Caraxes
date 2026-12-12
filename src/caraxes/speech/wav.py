"""Shared in-memory WAV decoding for local speech synthesizers."""

from __future__ import annotations

import io
import wave

import numpy as np

from caraxes.speech.errors import SpeechSynthesisError


def decode_wav_audio(audio_file: io.BytesIO) -> tuple[np.ndarray, int]:
    """Decode a mono 16-bit or 32-bit PCM WAV stream into normalized float32 samples."""
    audio_file.seek(0)
    with wave.open(audio_file, "rb") as wav:
        if (
            wav.getnchannels() != 1
            or wav.getsampwidth() not in {2, 4}
            or wav.getframerate() <= 0
        ):
            raise SpeechSynthesisError(
                "The offline speech synthesizer produced an unsupported audio format."
            )
        sample_width = wav.getsampwidth()
        dtype = np.int16 if sample_width == 2 else np.int32
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype=dtype)
        normalized = audio.astype(np.float32) / float(2 ** (sample_width * 8 - 1))
        return normalized, wav.getframerate()

"""Lazy-loaded, offline Piper speech synthesis and sounddevice playback."""

from __future__ import annotations

import contextlib
import io
import logging
import wave
from pathlib import Path
from threading import Lock

import numpy as np
import sounddevice as sd
from piper_tts.voice import PiperVoice

from caraxes.config import Settings
from caraxes.speech.errors import (
    SpeechError,
    SpeechModelUnavailableError,
    SpeechSynthesisError,
)
from caraxes.speech.wav import decode_wav_audio

logger = logging.getLogger(__name__)


class PiperSynthesizer:
    def __init__(self, settings: Settings) -> None:
        self.voice_path = settings.piper_voice_path
        self._voice: PiperVoice | None = None
        self._load_lock = Lock()

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        voice = self._get_voice()
        audio_file = io.BytesIO()
        wav_writer: wave.Wave_write | None = None
        try:
            wav_writer = wave.open(audio_file, "wb")
            voice.synthesize_wav(text, wav_writer)
            wav_writer.close()
            wav_writer = None
            return decode_wav_audio(audio_file)
        except SpeechError:
            raise
        except ImportError as exc:
            logger.exception("Offline speech synthesis failed (%s).", type(exc).__name__)
            raise SpeechSynthesisError(
                "Offline speech synthesis failed because a Piper runtime dependency could not be loaded."
            ) from exc
        except Exception as exc:
            logger.exception("Offline speech synthesis failed (%s).", type(exc).__name__)
            raise SpeechSynthesisError(
                "Offline speech synthesis failed. Check the configured Piper voice."
            ) from exc
        finally:
            if wav_writer is not None:
                with contextlib.suppress(wave.Error, OSError, ValueError):
                    wav_writer.close()
            audio_file.close()

    def _get_voice(self) -> PiperVoice:
        with self._load_lock:
            if self._voice is not None:
                return self._voice
            path = self.voice_path
            if path is None or not Path(path).is_file():
                logger.warning("Configured Piper voice model file is missing or unavailable.")
                raise SpeechModelUnavailableError(
                    "The offline Piper voice is not installed. Download a Piper voice "
                    "and set CARAXES_PIPER_VOICE_PATH."
                )
            try:
                self._voice = PiperVoice.load(str(path))
            except SpeechError:
                raise
            except Exception as exc:
                logger.exception("Failed to load Piper voice model (%s).", type(exc).__name__)
                raise SpeechModelUnavailableError(
                    "The configured Piper voice could not be loaded."
                ) from exc
            return self._voice


class SoundDevicePlayback:
    def play(self, audio: np.ndarray, sample_rate: int) -> None:
        if audio.size == 0:
            return
        try:
            sd.play(audio, samplerate=sample_rate, blocking=True)
        except (sd.PortAudioError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.exception("Audio playback failed (%s).", type(exc).__name__)
            raise SpeechSynthesisError(
                "Audio playback failed. Check the selected Windows output device."
            ) from exc

    def stop(self) -> None:
        sd.stop(ignore_errors=True)

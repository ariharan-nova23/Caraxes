"""Bounded in-memory microphone capture using PortAudio via sounddevice."""

from __future__ import annotations

import threading
import time

import numpy as np
import sounddevice as sd

from caraxes.speech.errors import MicrophoneUnavailableError


class SoundDeviceMicrophone:
    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        max_duration_seconds: int = 30,
        block_size: int = 1024,
    ) -> None:
        self.sample_rate = sample_rate
        self.max_duration_seconds = max_duration_seconds
        self.block_size = block_size

    def record_until_stopped(self, stop_event: threading.Event) -> np.ndarray:
        frames: list[np.ndarray] = []

        def capture(indata, frame_count, time_info, status) -> None:
            del frame_count, time_info
            if status:
                return
            frames.append(indata.copy())

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.block_size,
                callback=capture,
            ):
                deadline = time.monotonic() + self.max_duration_seconds
                while not stop_event.wait(0.05):
                    if time.monotonic() >= deadline:
                        break
        except (sd.PortAudioError, OSError, RuntimeError) as exc:
            raise MicrophoneUnavailableError(
                "Microphone could not be opened. Check Windows microphone privacy "
                "permissions and the selected input device."
            ) from exc

        if not frames:
            raise MicrophoneUnavailableError(
                "No microphone audio was captured. Check microphone permissions and try again."
            )
        return np.concatenate(frames, axis=0).reshape(-1).astype(np.float32, copy=False)

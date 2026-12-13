"""Bounded in-memory microphone capture and streaming using sounddevice."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd

from caraxes.speech.errors import MicrophoneUnavailableError
from caraxes.speech.protocols import VoiceActivityDetector

logger = logging.getLogger(__name__)

_DEFAULT_STREAM_BLOCK_SIZE = 512
_STREAM_QUEUE_MAX_CHUNKS = 64


class RollingAudioBuffer:
    """Fixed-capacity, zero-on-clear circular float32 buffer in memory."""

    def __init__(self, *, max_seconds: float = 2.5, sample_rate: int = 16000) -> None:
        if max_seconds <= 0:
            raise ValueError("max_seconds must be positive.")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.capacity = max(1, int(round(max_seconds * sample_rate)))
        self._buffer = np.zeros(self.capacity, dtype=np.float32)
        self._write_pos = 0
        self._length = 0
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        with self._lock:
            return self._length

    @property
    def duration_seconds(self) -> float:
        return self.size / float(self.sample_rate)

    def append(self, chunk: np.ndarray) -> None:
        samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
        count = samples.size
        if count == 0:
            return
        with self._lock:
            if count >= self.capacity:
                self._buffer[:] = samples[-self.capacity :]
                self._write_pos = 0
                self._length = self.capacity
                return

            first_part = min(count, self.capacity - self._write_pos)
            self._buffer[self._write_pos : self._write_pos + first_part] = samples[
                :first_part
            ]
            remainder = count - first_part
            if remainder > 0:
                self._buffer[:remainder] = samples[first_part:]
            self._write_pos = (self._write_pos + count) % self.capacity
            self._length = min(self.capacity, self._length + count)

    def snapshot(self) -> np.ndarray:
        with self._lock:
            if self._length == 0:
                return np.empty(0, dtype=np.float32)
            if self._length < self.capacity:
                return self._buffer[: self._length].copy()
            return np.concatenate(
                [self._buffer[self._write_pos :], self._buffer[: self._write_pos]]
            )

    def clear(self) -> None:
        with self._lock:
            self._buffer.fill(0.0)
            self._write_pos = 0
            self._length = 0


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
            logger.exception("Microphone capture failed (%s).", type(exc).__name__)
            raise MicrophoneUnavailableError(
                "Microphone could not be opened. Check Windows microphone privacy "
                "permissions and the selected input device."
            ) from exc

        if not frames:
            raise MicrophoneUnavailableError(
                "No microphone audio was captured. Check microphone permissions and try again."
            )
        return np.concatenate(frames, axis=0).reshape(-1).astype(np.float32, copy=False)

    def stream_audio(
        self,
        stop_event: threading.Event,
        on_chunk: Callable[[np.ndarray], object],
        *,
        block_size: int = _DEFAULT_STREAM_BLOCK_SIZE,
    ) -> None:
        """Stream bounded mono 16 kHz float32 chunks in memory until stopped."""
        for chunk in self._iter_chunks(stop_event, block_size=block_size):
            if on_chunk(chunk) is False:
                break

    def record_utterance(
        self,
        stop_event: threading.Event,
        *,
        vad: VoiceActivityDetector,
        silence_seconds: float = 1.2,
        vad_threshold: float = 0.5,
        pre_roll_seconds: float = 0.3,
        initial_speech_timeout_seconds: float = 5.0,
        block_size: int = _DEFAULT_STREAM_BLOCK_SIZE,
    ) -> np.ndarray:
        """Capture one spoken command in memory and stop after trailing silence."""
        if silence_seconds <= 0:
            raise ValueError("silence_seconds must be positive.")
        if not 0.0 < vad_threshold < 1.0:
            raise ValueError("vad_threshold must be strictly between 0 and 1.")

        pre_roll = RollingAudioBuffer(
            max_seconds=max(0.05, pre_roll_seconds),
            sample_rate=self.sample_rate,
        )
        speech_frames: list[np.ndarray] = []
        speech_started = False
        had_audio_chunks = False
        silent_samples = 0
        pre_speech_samples = 0
        total_samples = 0
        silence_sample_limit = int(round(silence_seconds * self.sample_rate))
        initial_sample_limit = int(round(initial_speech_timeout_seconds * self.sample_rate))
        max_sample_limit = int(round(self.max_duration_seconds * self.sample_rate))
        started_at = time.monotonic()
        overall_deadline = started_at + self.max_duration_seconds

        vad.reset()
        try:
            for chunk in self._iter_chunks(
                stop_event,
                block_size=block_size,
                deadline=overall_deadline,
            ):
                had_audio_chunks = True
                total_samples += chunk.size
                probability = vad.speech_probability(chunk)

                if probability >= vad_threshold:
                    if not speech_started:
                        speech_started = True
                        leading = pre_roll.snapshot()
                        if leading.size > 0:
                            speech_frames.append(leading)
                        pre_roll.clear()
                    silent_samples = 0
                    speech_frames.append(chunk)
                elif speech_started:
                    speech_frames.append(chunk)
                    silent_samples += chunk.size
                    if silent_samples >= silence_sample_limit:
                        break
                else:
                    pre_roll.append(chunk)
                    pre_speech_samples += chunk.size
                    now = time.monotonic()
                    if (
                        pre_speech_samples >= initial_sample_limit
                        or (now - started_at) >= initial_speech_timeout_seconds
                    ):
                        break

                if total_samples >= max_sample_limit:
                    break
        finally:
            pre_roll.clear()
            vad.reset()

        if not had_audio_chunks and not stop_event.is_set():
            raise MicrophoneUnavailableError(
                "No microphone audio was captured. Check microphone permissions and try again."
            )
        if not speech_frames:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(speech_frames, axis=0).reshape(-1).astype(
            np.float32, copy=False
        )

    def _iter_chunks(
        self,
        stop_event: threading.Event,
        *,
        block_size: int,
        deadline: float | None = None,
    ):
        chunk_queue: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=_STREAM_QUEUE_MAX_CHUNKS
        )

        def capture(indata, frame_count, time_info, status) -> None:
            del frame_count, time_info
            if status or stop_event.is_set():
                return
            samples = np.asarray(indata, dtype=np.float32).reshape(-1).copy()
            try:
                chunk_queue.put_nowait(samples)
            except queue.Full:
                try:
                    chunk_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    chunk_queue.put_nowait(samples)
                except queue.Full:
                    pass

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                callback=capture,
            ):
                while not stop_event.is_set():
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    try:
                        yield chunk_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
        except (sd.PortAudioError, OSError, RuntimeError) as exc:
            logger.exception("Microphone stream failed (%s).", type(exc).__name__)
            raise MicrophoneUnavailableError(
                "Microphone could not be opened. Check Windows microphone privacy "
                "permissions and the selected input device."
            ) from exc
        finally:
            while not chunk_queue.empty():
                try:
                    chunk_queue.get_nowait()
                except queue.Empty:
                    break

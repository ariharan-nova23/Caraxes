"""Cancellable background worker for wake-word standby, capture, local STT, and offline TTS."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from typing import Any

from PySide6.QtCore import QThread, Signal

from caraxes.speech.errors import SpeechError
from caraxes.speech.protocols import (
    AudioPlayback,
    Microphone,
    Synthesizer,
    Transcriber,
    VoiceActivityDetector,
    WakeWordDetector,
)

logger = logging.getLogger(__name__)


class VoiceWorker(QThread):
    """Run all potentially blocking voice and audio operations off the UI thread."""

    state_changed = Signal(str)
    transcription_ready = Signal(str)
    wake_word_detected = Signal()
    voice_error = Signal(str)
    ready = Signal()

    def __init__(
        self,
        microphone: Microphone,
        transcriber: Transcriber,
        synthesizer: Synthesizer,
        playback: AudioPlayback,
        parent: Any = None,
        *,
        wake_detector: WakeWordDetector | None = None,
        vad: VoiceActivityDetector | None = None,
        wake_word_enabled: bool = False,
        vad_threshold: float = 0.5,
        vad_silence_seconds: float = 1.2,
    ) -> None:
        super().__init__(parent)
        if wake_word_enabled and wake_detector is None:
            raise ValueError("wake_detector is required when wake_word_enabled is True.")
        self._microphone = microphone
        self._transcriber = transcriber
        self._synthesizer = synthesizer
        self._playback = playback
        self._wake_detector = wake_detector
        self._vad = vad
        self._wake_word_enabled = bool(wake_word_enabled)
        self._vad_threshold = vad_threshold
        self._vad_silence_seconds = vad_silence_seconds

        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._ready_event = threading.Event()
        self._record_stop: threading.Event | None = None
        self._wake_stop: threading.Event | None = None
        self._record_task: asyncio.Task | None = None
        self._wake_task: asyncio.Task | None = None
        self._speech_task: asyncio.Task | None = None
        self._awaiting_response = False
        self._stopping = False

    def run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        if self._wake_word_enabled:
            loop.call_soon(self._begin_wake_monitoring)
        self._ready_event.set()
        self.ready.emit()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()
            self._loop = None

    def start_listening(self) -> bool:
        return self._call_soon(self._begin_capture, False)

    def stop_listening(self) -> bool:
        with self._lock:
            stop_event = self._record_stop
            loop = self._loop
            if self._stopping or stop_event is None or loop is None:
                return False
        loop.call_soon_threadsafe(stop_event.set)
        return True

    def speak(self, text: str) -> bool:
        if not text.strip():
            return False
        return self._call_soon(self._begin_speaking, text)

    def stop_speaking(self) -> bool:
        return self._call_soon(self._cancel_speech)

    @property
    def wake_word_enabled(self) -> bool:
        with self._lock:
            return self._wake_word_enabled

    @property
    def wake_word_available(self) -> bool:
        return self._wake_detector is not None

    def set_wake_word_enabled(self, enabled: bool) -> bool:
        if enabled and self._wake_detector is None:
            return False
        return self._call_soon(self._apply_wake_word_enabled, bool(enabled))

    def resume_wake_word(self) -> bool:
        """Resume standby wake-word monitoring when an AI turn completes without TTS."""
        return self._call_soon(self._resume_wake_word)

    def _call_soon(self, callback, *args) -> bool:
        with self._lock:
            if self._stopping or self._loop is None:
                return False
            try:
                self._loop.call_soon_threadsafe(callback, *args)
            except RuntimeError:
                return False
        return True

    def _apply_wake_word_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._wake_word_enabled = enabled
            self._awaiting_response = False
        if enabled:
            self._begin_wake_monitoring()
            return
        if self._wake_task is not None and not self._wake_task.done():
            asyncio.create_task(self._disable_wake_monitoring_async())
            return
        if not self._has_active_capture_or_speech():
            self.state_changed.emit("idle")

    def _resume_wake_word(self) -> None:
        self._awaiting_response = False
        self._begin_wake_monitoring()

    def _has_active_capture_or_speech(self) -> bool:
        record_active = self._record_task is not None and not self._record_task.done()
        speech_active = self._speech_task is not None and not self._speech_task.done()
        return record_active or speech_active

    def _begin_wake_monitoring(self) -> None:
        if (
            self._stopping
            or not self._wake_word_enabled
            or self._wake_detector is None
            or self._awaiting_response
        ):
            return
        if self._wake_task is not None and not self._wake_task.done():
            return
        if self._has_active_capture_or_speech():
            return
        stop_event = threading.Event()
        with self._lock:
            self._wake_stop = stop_event
        self._wake_task = asyncio.create_task(self._monitor_wake_word(stop_event))

    async def _stop_wake_monitoring_async(self) -> None:
        with self._lock:
            task = self._wake_task
            stop_event = self._wake_stop
        if stop_event is not None:
            stop_event.set()
        if task is not None and not task.done() and task is not asyncio.current_task():
            await asyncio.gather(task, return_exceptions=True)

    async def _disable_wake_monitoring_async(self) -> None:
        await self._stop_wake_monitoring_async()
        if self._wake_word_enabled:
            self._begin_wake_monitoring()
        elif not self._has_active_capture_or_speech():
            self.state_changed.emit("idle")

    async def _monitor_wake_word(self, stop_event: threading.Event) -> None:
        assert self._wake_detector is not None
        current = asyncio.current_task()
        self.state_changed.emit("standby")
        detected = False
        try:
            detected = await asyncio.to_thread(
                self._wake_detector.wait_for_wake_word,
                stop_event,
            )
        except asyncio.CancelledError:
            raise
        except SpeechError as exc:
            logger.warning("Wake-word detection error (%s).", type(exc).__name__)
            with self._lock:
                self._wake_word_enabled = False
            self.voice_error.emit(str(exc))
        except Exception as exc:
            logger.exception("Wake-word detection failed (%s).", type(exc).__name__)
            with self._lock:
                self._wake_word_enabled = False
            self.voice_error.emit(
                "Wake-word detection failed. Check your microphone and local model."
            )
        finally:
            stop_event.set()
            with self._lock:
                if self._wake_stop is stop_event:
                    self._wake_stop = None
                if self._wake_task is current:
                    self._wake_task = None

        if (
            detected
            and not self._stopping
            and self._wake_word_enabled
            and not self._has_active_capture_or_speech()
        ):
            self.wake_word_detected.emit()
            self._begin_capture(auto_endpoint=True)
        elif not self._wake_word_enabled and not self._has_active_capture_or_speech():
            self.state_changed.emit("idle")

    def _begin_capture(self, auto_endpoint: bool = False) -> None:
        if self._record_task is not None and not self._record_task.done():
            return
        self._awaiting_response = False
        stop_event = threading.Event()
        with self._lock:
            self._record_stop = stop_event
        self._record_task = asyncio.create_task(
            self._capture_and_transcribe(stop_event, auto_endpoint=auto_endpoint)
        )

    async def _capture_and_transcribe(
        self,
        stop_event: threading.Event,
        *,
        auto_endpoint: bool = False,
    ) -> None:
        current = asyncio.current_task()
        await self._stop_wake_monitoring_async()
        if stop_event.is_set() or self._stopping:
            with self._lock:
                if self._record_stop is stop_event:
                    self._record_stop = None
                if self._record_task is current:
                    self._record_task = None
            if self._wake_word_enabled and not self._stopping:
                self._begin_wake_monitoring()
            else:
                self.state_changed.emit("idle")
            return

        self.state_changed.emit("listening")
        try:
            audio = await self._record_audio(stop_event, auto_endpoint=auto_endpoint)
            if audio.size == 0:
                if not auto_endpoint:
                    self.voice_error.emit("No speech was recognized. Try again.")
                return
            self.state_changed.emit("processing")
            text = await asyncio.to_thread(self._transcriber.transcribe, audio)
            del audio
            if text.strip():
                if self._wake_word_enabled:
                    self._awaiting_response = True
                self.transcription_ready.emit(text.strip())
            else:
                self.voice_error.emit("No speech was recognized. Try again.")
        except asyncio.CancelledError:
            raise
        except SpeechError as exc:
            self.voice_error.emit(str(exc))
        except Exception:
            logger.warning("Voice capture or local transcription failed.")
            self.voice_error.emit("Voice input failed. Check your microphone and local model.")
        finally:
            stop_event.set()
            with self._lock:
                if self._record_stop is stop_event:
                    self._record_stop = None
                if self._record_task is current:
                    self._record_task = None
            if (
                self._wake_word_enabled
                and not self._stopping
                and not self._awaiting_response
                and (self._speech_task is None or self._speech_task.done())
            ):
                self._begin_wake_monitoring()
            else:
                self.state_changed.emit("idle")

    async def _record_audio(
        self,
        stop_event: threading.Event,
        *,
        auto_endpoint: bool,
    ):
        record_utterance = getattr(self._microphone, "record_utterance", None)
        if auto_endpoint and self._vad is not None and callable(record_utterance):
            return await asyncio.to_thread(
                record_utterance,
                stop_event,
                vad=self._vad,
                silence_seconds=self._vad_silence_seconds,
                vad_threshold=self._vad_threshold,
            )
        return await asyncio.to_thread(
            self._microphone.record_until_stopped,
            stop_event,
        )

    def _begin_speaking(self, text: str) -> None:
        self._awaiting_response = False
        self._cancel_speech()
        self._speech_task = asyncio.create_task(self._synthesize_and_play(text))

    def _cancel_speech(self) -> None:
        task = self._speech_task
        if task is not None and not task.done():
            task.cancel()
        self._cancel_synthesizer()
        try:
            self._playback.stop()
        except Exception:
            logger.debug("Audio playback stop request failed.")
        self._speech_task = None

    def _cancel_synthesizer(self) -> None:
        cancel = getattr(self._synthesizer, "cancel", None)
        if not callable(cancel):
            return
        try:
            cancel()
        except Exception:
            logger.debug("Speech synthesis cancellation request failed.")

    async def _synthesize_and_play(self, text: str) -> None:
        current = asyncio.current_task()
        await self._stop_wake_monitoring_async()
        self.state_changed.emit("speaking")
        try:
            audio, sample_rate = await asyncio.to_thread(
                self._synthesizer.synthesize,
                text,
            )
            await asyncio.to_thread(self._playback.play, audio, sample_rate)
        except asyncio.CancelledError:
            await asyncio.to_thread(self._cancel_synthesizer)
            try:
                await asyncio.to_thread(self._playback.stop)
            except Exception:
                logger.debug("Audio playback did not stop cleanly.")
            raise
        except SpeechError as exc:
            logger.warning("Offline voice playback error (%s).", type(exc).__name__)
            self.voice_error.emit(str(exc))
        except Exception as exc:
            logger.exception("Offline speech playback failed (%s).", type(exc).__name__)
            self.voice_error.emit(
                "Offline voice playback failed. Check your offline speech voice and audio output."
            )
        finally:
            if self._speech_task is current:
                self._speech_task = None
            if (
                self._wake_word_enabled
                and not self._stopping
                and not self._awaiting_response
                and self._speech_task is None
                and (self._record_task is None or self._record_task.done())
            ):
                self._begin_wake_monitoring()
            elif self._speech_task is None:
                self.state_changed.emit("idle")

    def shutdown(self, timeout_ms: int = 3000) -> bool:
        """Stop capture, wake-word monitoring, and playback; cancel tasks; join thread."""
        with self._lock:
            if self._stopping:
                return self.wait(timeout_ms)
            self._stopping = True
            self._wake_word_enabled = False
            self._awaiting_response = False
            loop = self._loop
            stop_event = self._record_stop
            wake_stop = self._wake_stop

        if stop_event is not None:
            stop_event.set()
        if wake_stop is not None:
            wake_stop.set()

        if loop is None and self.isRunning():
            self._ready_event.wait(timeout_ms / 1000)
            loop = self._loop

        if loop is not None and loop.is_running():
            shutdown_future = asyncio.run_coroutine_threadsafe(
                self._shutdown_tasks(),
                loop,
            )
            try:
                shutdown_future.result(timeout=timeout_ms / 1000)
            except concurrent.futures.TimeoutError:
                shutdown_future.cancel()
            except Exception:
                logger.warning("Voice cleanup did not complete cleanly.")
            loop.call_soon_threadsafe(loop.stop)
        return self.wait(timeout_ms)

    async def _shutdown_tasks(self) -> None:
        await asyncio.to_thread(self._cancel_synthesizer)
        try:
            await asyncio.to_thread(self._playback.stop)
        except Exception:
            logger.debug("Audio playback stop request failed during shutdown.")

        current = asyncio.current_task()
        pending = [
            task for task in asyncio.all_tasks() if task is not current and not task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

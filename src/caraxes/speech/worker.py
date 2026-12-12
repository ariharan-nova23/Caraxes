"""Cancellable background worker for capture, local STT, and offline TTS."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from typing import Any

from PySide6.QtCore import QThread, Signal

from caraxes.speech.errors import SpeechError
from caraxes.speech.protocols import AudioPlayback, Microphone, Synthesizer, Transcriber

logger = logging.getLogger(__name__)


class VoiceWorker(QThread):
    """Run all potentially blocking voice and audio operations off the UI thread."""

    state_changed = Signal(str)
    transcription_ready = Signal(str)
    voice_error = Signal(str)
    ready = Signal()

    def __init__(
        self,
        microphone: Microphone,
        transcriber: Transcriber,
        synthesizer: Synthesizer,
        playback: AudioPlayback,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._microphone = microphone
        self._transcriber = transcriber
        self._synthesizer = synthesizer
        self._playback = playback
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._ready_event = threading.Event()
        self._record_stop: threading.Event | None = None
        self._record_task: asyncio.Task | None = None
        self._speech_task: asyncio.Task | None = None
        self._stopping = False

    def run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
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
        return self._call_soon(self._begin_capture)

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

    def _call_soon(self, callback, *args) -> bool:
        with self._lock:
            if self._stopping or self._loop is None:
                return False
            try:
                self._loop.call_soon_threadsafe(callback, *args)
            except RuntimeError:
                return False
        return True

    def _begin_capture(self) -> None:
        if self._record_task is not None and not self._record_task.done():
            return
        stop_event = threading.Event()
        self._record_stop = stop_event
        self._record_task = asyncio.create_task(self._capture_and_transcribe(stop_event))

    async def _capture_and_transcribe(self, stop_event: threading.Event) -> None:
        self.state_changed.emit("listening")
        try:
            audio = await asyncio.to_thread(
                self._microphone.record_until_stopped,
                stop_event,
            )
            self.state_changed.emit("processing")
            text = await asyncio.to_thread(self._transcriber.transcribe, audio)
            del audio
            if text.strip():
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
                self._record_task = None
            self.state_changed.emit("idle")

    def _begin_speaking(self, text: str) -> None:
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
            self.state_changed.emit("idle")

    def shutdown(self, timeout_ms: int = 3000) -> bool:
        """Stop capture and playback, cancel active tasks, and join the thread."""
        with self._lock:
            if self._stopping:
                return self.wait(timeout_ms)
            self._stopping = True
            loop = self._loop
            stop_event = self._record_stop

        if stop_event is not None:
            stop_event.set()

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

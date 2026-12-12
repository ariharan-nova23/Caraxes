"""Async AI service worker hosted on a dedicated Qt thread."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from typing import Any

from PySide6.QtCore import QThread, Signal

from caraxes.ai.conversation import ConversationManager
from caraxes.ai.exceptions import AIProviderError, ConversationInputError
from caraxes.config import RoutingPreference
from caraxes.ai.providers import AIProvider

logger = logging.getLogger(__name__)


class AIWorker(QThread):
    """Run provider coroutines off the GUI thread with bounded shutdown."""

    response_received = Signal(object)
    status_received = Signal(object)
    request_failed = Signal(str)
    busy_changed = Signal(bool)
    ready = Signal()

    def __init__(
        self,
        conversation: ConversationManager,
        local_provider: AIProvider,
        cloud_provider: AIProvider,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._conversation = conversation
        self._providers = (local_provider, cloud_provider)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._ready_event = threading.Event()
        self._chat_future: concurrent.futures.Future | None = None
        self._futures: set[concurrent.futures.Future] = set()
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

    def send_message(
        self,
        message: str,
        *,
        preference: RoutingPreference | None = None,
        allow_cloud: bool = True,
    ) -> bool:
        with self._lock:
            if self._stopping or self._loop is None:
                return False
            if self._chat_future is not None and not self._chat_future.done():
                return False
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self._conversation.send(
                        message,
                        preference=preference,
                        allow_cloud=allow_cloud,
                    ),
                    self._loop,
                )
            except RuntimeError:
                return False
            self._chat_future = future
            self._futures.add(future)

        self.busy_changed.emit(True)
        future.add_done_callback(self._handle_response)
        return True

    def refresh_status(self) -> bool:
        with self._lock:
            if self._stopping or self._loop is None:
                return False
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self._read_provider_status(), self._loop
                )
            except RuntimeError:
                return False
            self._futures.add(future)
        future.add_done_callback(self._handle_status)
        return True

    async def _read_provider_status(self) -> dict[str, object]:
        local_provider, cloud_provider = self._providers

        async def available(provider: AIProvider) -> bool:
            try:
                return await provider.is_available()
            except AIProviderError:
                return False

        local_available, cloud_available = await asyncio.gather(
            available(local_provider),
            available(cloud_provider),
        )
        return {
            "ollama": {
                "available": local_available,
                "model": local_provider.model,
            },
            "openai": {
                "available": cloud_available,
                "configured": cloud_available
                or getattr(cloud_provider, "is_configured", False),
                "model": cloud_provider.model,
            },
        }

    def _handle_response(self, future: concurrent.futures.Future) -> None:
        try:
            response = future.result()
        except concurrent.futures.CancelledError:
            response = None
        except ConversationInputError as exc:
            self.request_failed.emit(str(exc))
            response = None
        except AIProviderError as exc:
            self.request_failed.emit(exc.user_message)
            response = None
        except Exception:
            logger.error("Unexpected failure while completing an AI request.")
            self.request_failed.emit("Caraxes could not complete this request.")
            response = None

        with self._lock:
            self._futures.discard(future)
            if self._chat_future is future:
                self._chat_future = None
        if response is not None:
            self.response_received.emit(response)
        self.busy_changed.emit(False)

    def _handle_status(self, future: concurrent.futures.Future) -> None:
        try:
            status = future.result()
        except concurrent.futures.CancelledError:
            status = None
        except Exception:
            logger.warning("Provider status refresh failed.")
            status = None
        with self._lock:
            self._futures.discard(future)
        if status is not None:
            self.status_received.emit(status)

    def shutdown(self, timeout_ms: int = 2500) -> bool:
        """Cancel active work, close providers, and stop the worker thread."""
        with self._lock:
            if self._stopping:
                return self.wait(timeout_ms)
            self._stopping = True
            loop = self._loop
            futures = tuple(self._futures)

        for future in futures:
            future.cancel()

        if loop is None and self.isRunning():
            self._ready_event.wait(timeout_ms / 1000)
            loop = self._loop

        if loop is not None and loop.is_running():
            shutdown_future = asyncio.run_coroutine_threadsafe(
                self._cancel_tasks_and_close_providers(), loop
            )
            try:
                shutdown_future.result(timeout=timeout_ms / 1000)
            except concurrent.futures.TimeoutError:
                shutdown_future.cancel()
            except Exception:
                logger.warning("AI provider cleanup did not complete cleanly.")
            loop.call_soon_threadsafe(loop.stop)

        return self.wait(timeout_ms)

    async def _cancel_tasks_and_close_providers(self) -> None:
        current = asyncio.current_task()
        pending = [
            task for task in asyncio.all_tasks() if task is not current and not task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        for provider in self._providers:
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()

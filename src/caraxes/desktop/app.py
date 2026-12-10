"""Composition root and executable entry point for Caraxes Desktop."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from PySide6.QtWidgets import QApplication, QMessageBox

from caraxes.ai.conversation import ConversationManager
from caraxes.ai.openai_provider import OpenAIProvider
from caraxes.ai.ollama_provider import OllamaProvider
from caraxes.ai.routing import AIRouter
from caraxes.config import InvalidConfigurationError, Settings
from caraxes.desktop.main_window import MainWindow


def create_main_window(settings: Settings | None = None) -> MainWindow:
    """Create the desktop shell and compose the existing AI engine."""
    app_settings = settings or Settings.from_env()
    ollama = OllamaProvider(app_settings)
    openai = OpenAIProvider(app_settings)
    router = AIRouter(app_settings, ollama, openai)
    conversation = ConversationManager(router, app_settings)
    return MainWindow(app_settings, conversation, ollama, openai)


def main(argv: Sequence[str] | None = None) -> int:
    application = QApplication(list(argv) if argv is not None else sys.argv)
    application.setApplicationName("Caraxes")
    application.setOrganizationName("Caraxes")
    try:
        window = create_main_window()
    except InvalidConfigurationError as exc:
        QMessageBox.critical(None, "Caraxes configuration error", str(exc))
        return 2
    application.aboutToQuit.connect(window.worker.shutdown)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())

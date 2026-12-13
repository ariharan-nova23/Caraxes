"""Caraxes main window and presentation-only dashboard pages."""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from caraxes.ai.conversation import ConversationManager
from caraxes.ai.messages import AIResponse
from caraxes.ai.providers import AIProvider
from caraxes.config import RoutingPreference, Settings
from caraxes.desktop.ai_core import AICoreWidget
from caraxes.desktop.theme import DARK_THEME
from caraxes.desktop.worker import AIWorker
from caraxes.speech.microphone import SoundDeviceMicrophone
from caraxes.speech.piper import SoundDevicePlayback
from caraxes.speech.transcriber import FasterWhisperTranscriber
from caraxes.speech.tts import create_synthesizer
from caraxes.speech.vad import SileroVadDetector
from caraxes.speech.wake_word import VadWhisperWakeWordDetector
from caraxes.speech.worker import VoiceWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Native Qt Widgets shell for the Caraxes AI engine."""

    def __init__(
        self,
        settings: Settings,
        conversation: ConversationManager,
        local_provider: AIProvider,
        cloud_provider: AIProvider,
        voice_worker: VoiceWorker | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self._worker = AIWorker(
            conversation,
            local_provider,
            cloud_provider,
            self,
        )
        self._wake_initialization_error: str | None = None
        if voice_worker is None:
            microphone = SoundDeviceMicrophone(
                max_duration_seconds=settings.max_recording_seconds,
            )
            transcriber = FasterWhisperTranscriber(settings)
            vad: SileroVadDetector | None = None
            try:
                vad = SileroVadDetector()
                wake_detector = VadWhisperWakeWordDetector(
                    microphone,
                    vad,
                    transcriber,
                    phrase=settings.wake_word_phrase,
                    buffer_seconds=settings.wake_word_buffer_seconds,
                    vad_threshold=settings.vad_threshold,
                )
            except Exception:
                logger.exception("Could not initialize local wake-word detection.")
                wake_detector = None
                self._wake_initialization_error = (
                    "Wake-word detection is unavailable. Check the local voice setup."
                )
            self._voice_worker = VoiceWorker(
                microphone,
                transcriber,
                create_synthesizer(settings),
                SoundDevicePlayback(),
                self,
                wake_detector=wake_detector,
                vad=vad if wake_detector is not None else None,
                wake_word_enabled=settings.wake_word_enabled and wake_detector is not None,
                vad_threshold=settings.vad_threshold,
                vad_silence_seconds=settings.vad_silence_seconds,
            )
        else:
            self._voice_worker = voice_worker
        self._muted = False
        self._voice_state = "idle"
        self._voice_error_active = False
        self._voice_request_active = False
        self._wake_word_available = self._voice_worker.wake_word_available
        self._thinking_message: QFrame | None = None
        self._status_labels: dict[str, QLabel] = {}
        self._state_reset_timer = QTimer(self)
        self._state_reset_timer.setSingleShot(True)
        self._state_reset_timer.timeout.connect(
            lambda: self._set_assistant_state("IDLE")
        )
        self._voice_notice_reset_timer = QTimer(self)
        self._voice_notice_reset_timer.setSingleShot(True)
        self._voice_notice_reset_timer.timeout.connect(
            lambda: self.voice_notice.setStyleSheet("")
        )
        self._set_up_window()
        self._build_shell()
        self._worker.response_received.connect(self._on_response)
        self._worker.status_received.connect(self._on_provider_status)
        self._worker.busy_changed.connect(self._on_busy_changed)
        self._worker.request_failed.connect(self._on_request_failed)
        self._worker.ready.connect(self._worker_ready)
        self._voice_worker.state_changed.connect(self._on_voice_state)
        self._voice_worker.transcription_ready.connect(self._on_transcription)
        self._voice_worker.voice_error.connect(self._on_voice_error)
        self._voice_worker.ready.connect(self._voice_worker_ready)
        if self._wake_initialization_error is not None:
            self.voice_notice.setText(self._wake_initialization_error)
        elif not self._wake_word_available:
            self._wake_initialization_error = (
                "Wake-word detection is unavailable in this voice worker."
            )
        self._worker.start()
        self._voice_worker.start()

    @property
    def worker(self) -> AIWorker:
        """The background worker, exposed for lifecycle integration and tests."""
        return self._worker

    def _set_up_window(self) -> None:
        self.setWindowTitle("Caraxes — Personal AI")
        self.setObjectName("caraxesMainWindow")
        self.setMinimumSize(980, 680)
        self.resize(1280, 820)
        self.setStyleSheet(DARK_THEME)

    def _build_shell(self) -> None:
        shell = QWidget(self)
        shell_layout = QHBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        self.setCentralWidget(shell)

        sidebar = self._build_sidebar()
        shell_layout.addWidget(sidebar)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(24, 0, 26, 22)
        content_layout.setSpacing(0)
        content_layout.addWidget(self._build_top_bar())

        self.pages = QStackedWidget()
        self.pages.setObjectName("mainPages")
        self.home_page = self._build_home_page()
        self.chat_page = self._build_chat_page()
        self.memory_page = self._build_placeholder_page(
            "MEMORY",
            "A memory that belongs to you.",
            "Opt-in persistent memory is planned for Checkpoint 8. Nothing from this session is saved.",
        )
        self.automation_page = self._build_placeholder_page(
            "AUTOMATION",
            "Intentional, user-approved actions.",
            "Automation is not available yet. Caraxes will not run commands or operate your computer in this checkpoint.",
        )
        self.settings_page = self._build_settings_page()
        for page in (
            self.home_page,
            self.chat_page,
            self.memory_page,
            self.automation_page,
            self.settings_page,
        ):
            self.pages.addWidget(page)
        content_layout.addWidget(self.pages, 1)
        shell_layout.addWidget(content, 1)
        self._show_page("home")

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(218)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(19, 25, 16, 20)
        layout.setSpacing(7)

        brand = QLabel("CARAXES")
        brand.setObjectName("brandMark")
        caption = QLabel("PERSONAL INTELLIGENCE")
        caption.setObjectName("brandCaption")
        caption.setStyleSheet("font-size: 8px; letter-spacing: 1.1px;")
        layout.addWidget(brand)
        layout.addWidget(caption)
        layout.addSpacing(32)

        self.nav_buttons: dict[str, QPushButton] = {}
        nav_items = (
            ("home", "⌂", "Home"),
            ("chat", "◈", "Chat"),
            ("memory", "◎", "Memory"),
            ("automation", "⌘", "Automation"),
            ("settings", "⚙", "Settings"),
        )
        for page_id, icon, title in nav_items:
            button = QPushButton(f"{icon}   {title}")
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(
                lambda checked=False, selected=page_id: self._show_page(selected)
            )
            self.nav_buttons[page_id] = button
            layout.addWidget(button)

        layout.addStretch(1)
        local_label = QLabel("LOCAL-FIRST ROUTING")
        local_label.setObjectName("brandCaption")
        local_label.setStyleSheet("font-size: 8px; letter-spacing: 1px;")
        layout.addWidget(local_label)
        footer = QLabel("YOUR DATA. YOUR CHOICE.")
        footer.setObjectName("mutedText")
        footer.setStyleSheet("font-size: 8px; letter-spacing: 0.8px;")
        layout.addWidget(footer)
        return sidebar

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topBar")
        bar.setFixedHeight(72)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(2, 0, 0, 0)
        title = QLabel("Home")
        title.setObjectName("pageTitle")
        self.page_title = title
        layout.addWidget(title)
        layout.addStretch(1)
        self.connection_status = QLabel("◌  CONNECTING")
        self.connection_status.setObjectName("connectionPill")
        self.connection_status.setAccessibleName("AI provider connection status")
        layout.addWidget(self.connection_status)
        return bar

    def _build_home_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 25, 0, 0)
        layout.setSpacing(20)

        eyebrow = QLabel("CARAXES  /  PERSONAL AI")
        eyebrow.setObjectName("eyebrow")
        layout.addWidget(eyebrow)

        hero = QFrame()
        hero.setObjectName("heroCard")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(30, 18, 30, 20)
        hero_layout.setSpacing(24)
        self.ai_core = AICoreWidget()
        hero_layout.addWidget(self.ai_core, 0, Qt.AlignmentFlag.AlignCenter)

        intro = QVBoxLayout()
        intro.setSpacing(12)
        status = QLabel("●  <span style='color:#63dba6'>READY WHEN YOU ARE</span>")
        status.setTextFormat(Qt.TextFormat.RichText)
        status.setObjectName("eyebrow")
        intro.addWidget(status)
        title = QLabel("Intelligence,\nin balance.")
        title.setObjectName("heroTitle")
        intro.addWidget(title)
        subtitle = QLabel(
            "A thoughtful assistant with local and cloud intelligence, "
            "routed with privacy in mind."
        )
        subtitle.setObjectName("bodyText")
        subtitle.setWordWrap(True)
        intro.addWidget(subtitle)
        self.assistant_status = QLabel("IDLE  ·  READY TO ASSIST")
        self.assistant_status.setObjectName("brandCaption")
        intro.addWidget(self.assistant_status)
        self.start_chat_button = QPushButton("Start a conversation   →")
        self.start_chat_button.setObjectName("primaryButton")
        self.start_chat_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_chat_button.clicked.connect(lambda: self._show_page("chat"))
        intro.addWidget(self.start_chat_button, 0, Qt.AlignmentFlag.AlignLeft)
        intro.addStretch(1)
        hero_layout.addLayout(intro, 1)
        layout.addWidget(hero, 1)

        section_header = QHBoxLayout()
        section_title = QLabel("SYSTEM OVERVIEW")
        section_title.setObjectName("eyebrow")
        section_header.addWidget(section_title)
        section_header.addStretch(1)
        self.refresh_button = QPushButton("↻  Refresh status")
        self.refresh_button.setObjectName("utilityButton")
        self.refresh_button.clicked.connect(self._worker.refresh_status)
        section_header.addWidget(self.refresh_button)
        layout.addLayout(section_header)

        cards = QHBoxLayout()
        cards.setSpacing(13)
        self._add_status_card(cards, "ollama", "LOCAL ENGINE", "Checking…", "Ollama")
        self._add_status_card(cards, "openai", "CLOUD ENGINE", "Checking…", "OpenAI")
        self._add_status_card(
            cards,
            "routing",
            "ROUTING MODE",
            self.settings.routing_preference.value.upper(),
            "Privacy-aware selection",
        )
        self._add_status_card(
            cards, "active", "ACTIVE PROVIDER", "READY", "Selected per request"
        )
        layout.addLayout(cards)
        return page

    def _add_status_card(
        self,
        layout: QHBoxLayout,
        key: str,
        heading: str,
        value: str,
        detail: str,
    ) -> None:
        card = QFrame()
        card.setObjectName("statusCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(17, 15, 14, 14)
        card_layout.setSpacing(8)
        title = QLabel(heading)
        title.setObjectName("cardTitle")
        card_layout.addWidget(title)
        status = QLabel(value)
        status.setObjectName("cardValue")
        status.setWordWrap(True)
        self._status_labels[key] = status
        card_layout.addWidget(status)
        description = QLabel(detail)
        description.setObjectName("cardDetail")
        description.setWordWrap(True)
        card_layout.addWidget(description)
        layout.addWidget(card, 1)

    def _build_chat_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 19, 0, 0)
        layout.setSpacing(13)

        heading = QHBoxLayout()
        heading.setSpacing(12)
        labels = QVBoxLayout()
        eyebrow = QLabel("PRIVATE BY DEFAULT")
        eyebrow.setObjectName("eyebrow")
        title = QLabel("Your conversation")
        title.setObjectName("pageTitle")
        title.setStyleSheet("font-size: 21px;")
        labels.addWidget(eyebrow)
        labels.addWidget(title)
        heading.addLayout(labels)
        heading.addStretch(1)
        self.routing_badge = QLabel(
            f"◈  ROUTING · {self.settings.routing_preference.value.upper()}"
        )
        self.routing_badge.setObjectName("connectionPill")
        heading.addWidget(self.routing_badge)
        layout.addLayout(heading)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.message_container = QWidget()
        self.message_layout = QVBoxLayout(self.message_container)
        self.message_layout.setContentsMargins(9, 8, 9, 10)
        self.message_layout.setSpacing(12)
        self.message_layout.addStretch(1)
        scroll.setWidget(self.message_container)
        self.message_scroll = scroll
        layout.addWidget(scroll, 1)

        voice_toolbar = QHBoxLayout()
        voice_toolbar.setSpacing(9)
        self.voice_status_label = QLabel("VOICE IDLE  ·  LOCAL PROCESSING")
        self.voice_status_label.setObjectName("mutedText")
        self.voice_status_label.setAccessibleName("Voice interaction status")
        voice_toolbar.addWidget(self.voice_status_label, 1)

        self.mute_button = QPushButton("◖  Mute")
        self.mute_button.setObjectName("utilityButton")
        self.mute_button.setCheckable(True)
        self.mute_button.setToolTip("Mute or enable offline speech playback.")
        self.mute_button.clicked.connect(self._toggle_mute)
        voice_toolbar.addWidget(self.mute_button)

        self.stop_speaking_button = QPushButton("■  Stop speaking")
        self.stop_speaking_button.setObjectName("utilityButton")
        self.stop_speaking_button.setEnabled(False)
        self.stop_speaking_button.setToolTip("Stop current speech playback.")
        self.stop_speaking_button.clicked.connect(self._voice_worker.stop_speaking)
        voice_toolbar.addWidget(self.stop_speaking_button)
        layout.addLayout(voice_toolbar)

        self.voice_notice = QLabel(
            "Voice processing and voice chat stay on this computer. "
            "Model downloads are manual; recordings are not saved."
        )
        self.voice_notice.setObjectName("mutedText")
        self.voice_notice.setWordWrap(True)
        layout.addWidget(self.voice_notice)

        composer = QHBoxLayout()
        composer.setSpacing(8)
        self.chat_input = QLineEdit()
        self.chat_input.setObjectName("chatInput")
        self.chat_input.setPlaceholderText("Ask Caraxes anything…")
        self.chat_input.setAccessibleName("Message Caraxes")
        self.chat_input.setEnabled(False)
        self.chat_input.returnPressed.connect(self._send_message)
        composer.addWidget(self.chat_input, 1)

        self.mic_button = QPushButton("●  Start listening")
        self.mic_button.setObjectName("utilityButton")
        self.mic_button.setEnabled(False)
        self.mic_button.setToolTip(
            "Start local microphone capture. Click again to stop and transcribe."
        )
        self.mic_button.setAccessibleName("Start microphone listening")
        self.mic_button.clicked.connect(self._toggle_listening)
        composer.addWidget(self.mic_button)

        self.send_button = QPushButton("Send  ↑")
        self.send_button.setObjectName("primaryButton")
        self.send_button.setEnabled(False)
        self.send_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_button.clicked.connect(self._send_message)
        composer.addWidget(self.send_button)
        layout.addLayout(composer)

        notice = QLabel(
            "AI responses can be inaccurate. Caraxes does not execute commands or change files."
        )
        notice.setObjectName("mutedText")
        notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(notice)
        return page

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 25, 0, 0)
        layout.setSpacing(17)
        eyebrow = QLabel("PREFERENCES")
        eyebrow.setObjectName("eyebrow")
        layout.addWidget(eyebrow)
        title = QLabel("Settings")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        description = QLabel(
            "Provider credentials are read from your environment and never shown here."
        )
        description.setObjectName("bodyText")
        layout.addWidget(description)
        layout.addWidget(self._build_wake_word_row())
        layout.addWidget(
            self._settings_row(
                "Automatic routing",
                f"Preference: {self.settings.routing_preference.value}. Local is preferred "
                "for routine requests; privacy safeguards keep sensitive content local "
                "unless explicitly permitted.",
                "ON",
            )
        )
        layout.addWidget(
            self._settings_row(
                "Ollama · Local",
                f"Model: {self.settings.ollama_model}  ·  "
                f"Endpoint: {self.settings.ollama_base_url}",
                "Checking…",
                "ollama",
            )
        )
        layout.addWidget(
            self._settings_row(
                "OpenAI · Cloud",
                f"Model: {self.settings.openai_model}  ·  "
                "API use may incur separate charges.",
                "Checking…",
                "openai",
            )
        )
        layout.addWidget(
            self._settings_row(
                "Theme",
                "The Caraxes dark interface is active.",
                "DARK",
            )
        )
        layout.addStretch(1)
        return page

    def _build_wake_word_row(self) -> QFrame:
        row = QFrame()
        row.setObjectName("panelCard")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(19, 15, 19, 15)
        text = QVBoxLayout()
        title = QLabel("Wake word")
        title.setObjectName("cardValue")
        subtitle = QLabel(
            f'Listen locally for "{self.settings.wake_word_phrase}" to start a voice command. '
            "Audio stays in memory and is never sent to a cloud service or saved."
        )
        subtitle.setObjectName("mutedText")
        subtitle.setWordWrap(True)
        text.addWidget(title)
        text.addWidget(subtitle)
        row_layout.addLayout(text, 1)

        controls = QVBoxLayout()
        self.wake_word_status = QLabel("Disabled")
        self.wake_word_status.setObjectName("brandCaption")
        self.wake_word_status.setAccessibleName("Wake word status")
        self.wake_word_status.setAlignment(Qt.AlignmentFlag.AlignRight)
        controls.addWidget(self.wake_word_status)
        self.wake_word_toggle = QPushButton("Wake word: OFF")
        self.wake_word_toggle.setObjectName("utilityButton")
        self.wake_word_toggle.setCheckable(True)
        self.wake_word_toggle.setChecked(self._voice_worker.wake_word_enabled)
        self.wake_word_toggle.setEnabled(self._wake_word_available)
        self.wake_word_toggle.setAccessibleName("Wake word listening toggle")
        self.wake_word_toggle.setToolTip(
            "Enable or disable local wake-word monitoring."
        )
        self.wake_word_toggle.toggled.connect(self._toggle_wake_word)
        controls.addWidget(self.wake_word_toggle, 0, Qt.AlignmentFlag.AlignRight)
        row_layout.addLayout(controls)
        self._update_wake_word_status()
        return row

    def _settings_row(
        self,
        heading: str,
        detail: str,
        value: str,
        status_key: str | None = None,
    ) -> QFrame:
        row = QFrame()
        row.setObjectName("panelCard")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(19, 15, 19, 15)
        text = QVBoxLayout()
        title = QLabel(heading)
        title.setObjectName("cardValue")
        subtitle = QLabel(detail)
        subtitle.setObjectName("mutedText")
        subtitle.setWordWrap(True)
        text.addWidget(title)
        text.addWidget(subtitle)
        row_layout.addLayout(text, 1)
        value_label = QLabel(value)
        value_label.setObjectName("brandCaption")
        if status_key is not None:
            self._status_labels[f"{status_key}_settings"] = value_label
        row_layout.addWidget(value_label)
        return row

    def _build_placeholder_page(self, label: str, title: str, detail: str) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 26, 0, 0)
        eyebrow = QLabel(label)
        eyebrow.setObjectName("eyebrow")
        layout.addWidget(eyebrow)
        layout.addStretch(1)
        card = QFrame()
        card.setObjectName("placeholderCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(35, 38, 35, 38)
        card_layout.setSpacing(12)
        heading = QLabel(title)
        heading.setObjectName("heroTitle")
        heading.setStyleSheet("font-size: 27px;")
        heading.setWordWrap(True)
        message = QLabel(detail)
        message.setObjectName("bodyText")
        message.setWordWrap(True)
        card_layout.addWidget(heading)
        card_layout.addWidget(message)
        layout.addWidget(card)
        layout.addStretch(1)
        return page

    def _show_page(self, page_id: str) -> None:
        pages = {
            "home": (self.home_page, "Home"),
            "chat": (self.chat_page, "Chat"),
            "memory": (self.memory_page, "Memory"),
            "automation": (self.automation_page, "Automation"),
            "settings": (self.settings_page, "Settings"),
        }
        page, title = pages[page_id]
        self.pages.setCurrentWidget(page)
        self.page_title.setText(title)
        for key, button in self.nav_buttons.items():
            button.setChecked(key == page_id)

    def _send_message(
        self,
        *,
        preference: RoutingPreference | None = None,
        allow_cloud: bool = True,
        sender: str = "You",
    ) -> None:
        text = self.chat_input.text().strip()
        if not text or not self._worker.send_message(
            text,
            preference=preference,
            allow_cloud=allow_cloud,
        ):
            return
        self.chat_input.clear()
        self._append_message(sender, text, "user")
        self._thinking_message = self._append_message(
            "CARAXES", "Thinking through your request…", "assistant"
        )
        self._scroll_to_bottom()

    def _on_response(self, response: AIResponse) -> None:
        self._remove_thinking_message()
        self._voice_request_active = False
        if response.success:
            provider = (response.provider or "AI").upper()
            source = f"{provider}  ·  {response.model or 'Configured model'}"
            self._append_message("CARAXES", response.text, "assistant", source)
            self._status_labels["active"].setText(
                f"{provider}\n{response.model or 'Configured model'}"
            )
            self._set_assistant_state("RESPONDING")
            if not self._muted:
                if not self._voice_worker.speak(response.text):
                    self._voice_worker.resume_wake_word()
            else:
                self._voice_worker.resume_wake_word()
        else:
            if response.provider:
                self._status_labels["active"].setText(
                    f"{response.provider.upper()}\nUNAVAILABLE"
                )
            self._append_message(
                "NOTICE",
                response.error or "No AI provider could complete this request.",
                "error",
            )
            self._set_assistant_state("ERROR")
            self._voice_worker.resume_wake_word()
        self._scroll_to_bottom()
        self._state_reset_timer.start(1800)

    def _on_request_failed(self, message: str) -> None:
        self._remove_thinking_message()
        self._voice_request_active = False
        self._append_message("NOTICE", message, "error")
        self._set_assistant_state("ERROR")
        self._voice_worker.resume_wake_word()
        self._scroll_to_bottom()
        self._state_reset_timer.start(2500)

    def _on_busy_changed(self, busy: bool) -> None:
        self.send_button.setEnabled(not busy)
        self.chat_input.setEnabled(not busy)
        if busy:
            self._set_assistant_state("THINKING")
        elif self.assistant_status.text() == "THINKING  ·  WORKING":
            self._set_assistant_state("IDLE")

    def _set_assistant_state(self, state: str) -> None:
        self.assistant_status.setText(f"{state}  ·  {'WORKING' if state == 'THINKING' else 'READY'}")
        self.ai_core.set_state(state.lower())

    def _append_message(
        self,
        sender: str,
        text: str,
        role: str,
        detail: str | None = None,
    ) -> QFrame:
        bubble = QFrame()
        bubble.setObjectName("messageBubble")
        bubble.setProperty("role", role)
        bubble.setMaximumWidth(740)
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(15, 11, 15, 12)
        bubble_layout.setSpacing(6)
        meta = QLabel(sender if detail is None else f"{sender}  ·  {detail}")
        meta.setObjectName("messageMeta")
        meta.setTextFormat(Qt.TextFormat.PlainText)
        bubble_layout.addWidget(meta)
        body = QLabel(text)
        body.setObjectName("messageText")
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        bubble_layout.addWidget(body)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addStretch(1) if role == "user" else None
        row_layout.addWidget(bubble)
        row_layout.addStretch(1) if role != "user" else None
        index = max(0, self.message_layout.count() - 1)
        self.message_layout.insertWidget(index, row)
        bubble._message_row = row
        return bubble

    def _remove_thinking_message(self) -> None:
        bubble = self._thinking_message
        self._thinking_message = None
        if bubble is None:
            return
        row = getattr(bubble, "_message_row", None)
        if row is not None:
            self.message_layout.removeWidget(row)
            row.deleteLater()

    def _scroll_to_bottom(self) -> None:
        QTimer.singleShot(
            0,
            lambda: self.message_scroll.verticalScrollBar().setValue(
                self.message_scroll.verticalScrollBar().maximum()
            ),
        )

    def _worker_ready(self) -> None:
        self.chat_input.setEnabled(True)
        self.send_button.setEnabled(True)
        self._worker.refresh_status()

    def _voice_worker_ready(self) -> None:
        self._wake_word_available = self._voice_worker.wake_word_available
        self.wake_word_toggle.setEnabled(self._wake_word_available)
        self.wake_word_toggle.setChecked(self._voice_worker.wake_word_enabled)
        self.mic_button.setEnabled(True)
        if self._wake_initialization_error is not None:
            self._on_voice_error(self._wake_initialization_error)
        else:
            self._on_voice_state("idle")

    def _toggle_wake_word(self, enabled: bool) -> None:
        if not self._voice_worker.set_wake_word_enabled(enabled):
            self.wake_word_toggle.blockSignals(True)
            self.wake_word_toggle.setChecked(self._voice_worker.wake_word_enabled)
            self.wake_word_toggle.blockSignals(False)
            self._on_voice_error(
                "Wake-word detection is unavailable. Check the local voice setup."
            )
            return
        self.wake_word_toggle.setText(
            "Wake word: ON" if enabled else "Wake word: OFF"
        )
        self._voice_error_active = False
        self._on_voice_state("standby" if enabled else "idle")

    def _update_wake_word_status(self) -> None:
        if self._voice_error_active:
            label = "Error / unavailable"
        elif self._voice_state == "standby":
            label = f'Standby – listening for "{self.settings.wake_word_phrase}"'
        elif self._voice_state == "listening":
            label = "Listening for command"
        elif self._voice_state == "processing" or self._voice_request_active:
            label = "Processing"
        elif self._voice_state == "speaking":
            label = "Speaking"
        elif self.wake_word_toggle.isChecked() and not self._voice_request_active:
            label = f'Standby – listening for "{self.settings.wake_word_phrase}"'
        else:
            label = "Disabled"
        self.wake_word_status.setText(label)

    def _toggle_listening(self) -> None:
        self.voice_notice.clear()
        if self._voice_state in {"listening", "processing"}:
            self._voice_worker.stop_listening()
            return
        self.mic_button.setEnabled(False)
        if not self._voice_worker.start_listening():
            self.mic_button.setEnabled(True)
            self._on_voice_error("Voice input is still starting. Try again.")

    def _toggle_mute(self, muted: bool) -> None:
        self._muted = muted
        self.mute_button.setText("◖  Unmute" if muted else "◖  Mute")
        self.voice_status_label.setText(
            f"VOICE {self._voice_state.upper()}  ·  {'MUTED' if muted else 'LOCAL AUDIO'}"
        )
        if muted:
            self._voice_worker.stop_speaking()

    def _on_voice_state(self, state: str) -> None:
        if state == "idle" and self._voice_error_active:
            state = "error"
        elif state == "idle" and self._voice_request_active:
            state = "processing"
        elif state == "idle" and self._voice_worker.wake_word_enabled:
            state = "standby"
        elif state not in {"idle", "error"}:
            self._voice_error_active = False
        self._voice_state = state
        labels = {
            "idle": "DISABLED",
            "standby": f'STANDBY  ·  LISTENING FOR "{self.settings.wake_word_phrase}"',
            "listening": "LISTENING  ·  SPEAK NOW",
            "processing": "PROCESSING  ·  TRANSCRIBING LOCALLY",
            "speaking": "SPEAKING  ·  OFFLINE VOICE",
            "error": "ERROR / UNAVAILABLE",
        }
        self.voice_status_label.setText(
            f"{labels.get(state, 'VOICE ' + state.upper())}  ·  "
            f"{'MUTED' if self._muted else 'LOCAL AUDIO'}"
        )
        self.wake_word_toggle.setText(
            "Wake word: ON" if self._voice_worker.wake_word_enabled else "Wake word: OFF"
        )
        if state == "error" and not self._voice_worker.wake_word_enabled:
            self.wake_word_toggle.blockSignals(True)
            self.wake_word_toggle.setChecked(False)
            self.wake_word_toggle.blockSignals(False)
        self.mic_button.setEnabled(state not in {"processing"})
        self.mic_button.setText(
            "■  Stop listening"
            if state == "listening"
            else ("◌  Transcribing…" if state == "processing" else "●  Start listening")
        )
        self.stop_speaking_button.setEnabled(state == "speaking" and not self._muted)
        self._update_wake_word_status()

    def _on_transcription(self, text: str) -> None:
        self._voice_request_active = True
        self._on_voice_state("processing")
        self.chat_input.setText(text)
        self._show_page("chat")
        if not self._worker.send_message(
            text,
            preference=RoutingPreference.LOCAL,
            allow_cloud=False,
        ):
            self._voice_request_active = False
            self.voice_notice.setText(
                "Speech recognized and left in the message box because Caraxes is busy."
            )
            self.chat_input.setFocus()
            self._voice_worker.resume_wake_word()
            self._update_wake_word_status()
            return
        self.chat_input.clear()
        self._append_message("YOU · VOICE", text, "user")
        self._thinking_message = self._append_message(
            "CARAXES", "Thinking through your request…", "assistant"
        )
        self._scroll_to_bottom()

    def _on_voice_error(self, message: str) -> None:
        self._voice_error_active = True
        self.voice_notice.setText(message)
        self.voice_notice.setStyleSheet("color: #ff8296;")
        self._on_voice_state("error")
        self._voice_notice_reset_timer.start(5000)

    def _on_provider_status(self, status: dict[str, object]) -> None:
        ollama = status["ollama"]
        openai = status["openai"]
        assert isinstance(ollama, dict) and isinstance(openai, dict)

        local_available = bool(ollama["available"])
        cloud_available = bool(openai["available"])
        self._status_labels["ollama"].setText(
            f"{'ONLINE' if local_available else 'OFFLINE'}\n{ollama['model']}"
        )
        self._status_labels["openai"].setText(
            f"{'ONLINE' if cloud_available else 'OFFLINE'}\n{openai['model']}"
        )
        self._status_labels["active"].setText(
            f"{int(local_available) + int(cloud_available)} / 2 READY"
        )
        self._status_labels["ollama_settings"].setText(
            "ONLINE" if local_available else "OFFLINE"
        )
        configured = bool(openai["configured"])
        self._status_labels["openai_settings"].setText(
            "ONLINE" if cloud_available else ("OFFLINE" if configured else "NOT SET")
        )
        available_count = int(local_available) + int(cloud_available)
        self.connection_status.setText(
            f"●  {available_count} OF 2 PROVIDERS READY"
            if available_count
            else "○  NO PROVIDERS AVAILABLE"
        )

    def closeEvent(self, event) -> None:
        self._state_reset_timer.stop()
        self._voice_notice_reset_timer.stop()
        voice_stopped = self._voice_worker.shutdown()
        ai_stopped = self._worker.shutdown()
        if voice_stopped and ai_stopped:
            event.accept()
        else:
            event.ignore()


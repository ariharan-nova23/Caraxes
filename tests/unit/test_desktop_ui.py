import asyncio
import threading
import time

import numpy as np

from caraxes.ai.conversation import ConversationManager
from caraxes.ai.messages import AIResponse, ProviderReply
from caraxes.ai.routing import AIRouter
from caraxes.config import Settings
from caraxes.desktop import main_window as main_window_module
from caraxes.desktop.main_window import MainWindow
from caraxes.speech.worker import VoiceWorker


class FakeProvider:
    def __init__(self, name, model, *, available=True):
        self.name = name
        self.model = model
        self.available = available
        self.calls = []

    async def is_available(self):
        return self.available

    async def generate(self, messages):
        self.calls.append(tuple(messages))
        return ProviderReply(f"Reply from {self.name}", self.model)

    async def aclose(self):
        return None


class RecordingRouter(AIRouter):
    def __init__(self, *args):
        super().__init__(*args)
        self.request_options = []

    async def respond(self, messages, **kwargs):
        self.request_options.append(kwargs)
        return await super().respond(messages, **kwargs)


class FakeConversation:
    def __init__(self, *, result=None, delay=0, failure=None):
        self.result = result or AIResponse(
            text="A mocked response from Caraxes.",
            provider="ollama",
            model="test-model",
            routing_reason="local",
            success=True,
        )
        self.delay = delay
        self.failure = failure
        self.messages = []
        self.options = []

    async def send(self, message, **kwargs):
        self.messages.append(message)
        self.options.append(kwargs)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failure:
            raise self.failure
        return self.result


class FakeMicrophone:
    def __init__(self):
        self.started = False

    def record_until_stopped(self, stop_event):
        self.started = True
        stop_event.wait(2)
        return np.ones(1600, dtype=np.float32)


class FakeTranscriber:
    def __init__(self, text="Recognized local speech"):
        self.text = text

    def transcribe(self, audio):
        assert audio.size
        return self.text


class FakeSynthesizer:
    def synthesize(self, text):
        return np.ones(160, dtype=np.float32), 22050


class FakePlayback:
    def __init__(self):
        self.started = False
        self.stop_requested = False

    def play(self, audio, sample_rate):
        assert audio.size
        assert sample_rate == 22050
        self.started = True
        self.stop_requested = False
        while not self.stop_requested:
            time.sleep(0.01)

    def stop(self):
        self.stop_requested = True


def _create_window(
    qtbot,
    *,
    conversation=None,
    local=None,
    cloud=None,
    transcript="Recognized local speech",
    settings=None,
    voice_worker=None,
):
    settings = settings or Settings(openai_api_key=None)
    local = local or FakeProvider("ollama", "qwen-test")
    cloud = cloud or FakeProvider("openai", "gpt-test", available=False)
    conversation = conversation or FakeConversation()
    playback = FakePlayback()
    voice = voice_worker or VoiceWorker(
        FakeMicrophone(), FakeTranscriber(transcript), FakeSynthesizer(), playback
    )
    window = MainWindow(settings, conversation, local, cloud, voice_worker=voice)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(
        lambda: window.chat_input.isEnabled() and window.mic_button.isEnabled()
    )
    return window, conversation, local, cloud, playback


def _visible_text(window):
    return [label.text() for label in window.findChildren(type(window.page_title))]


def test_main_window_initializes_dashboard_and_navigation(qtbot):
    window, _, _, _, _ = _create_window(qtbot)

    assert window.windowTitle() == "Caraxes — Personal AI"
    assert window.pages.count() == 5
    assert window.nav_buttons["home"].isChecked()
    assert window.mic_button.isEnabled()
    assert window.mute_button.isEnabled()
    assert not window.stop_speaking_button.isEnabled()
    assert window.interaction_dock.isVisible()
    assert window.voice_waveform.isVisible()
    assert window.start_chat_button.isVisible()

    window.nav_buttons["chat"].click()
    assert window.pages.currentWidget() is window.chat_page
    assert window.interaction_dock.isVisible()
    window.nav_buttons["memory"].click()
    assert window.pages.currentWidget() is window.memory_page
    window.nav_buttons["automation"].click()
    assert window.pages.currentWidget() is window.automation_page
    window.nav_buttons["settings"].click()
    assert window.pages.currentWidget() is window.settings_page

    window.close()
    assert not window.worker.isRunning()
    assert not window._voice_worker.isRunning()


def test_chat_uses_existing_router_and_shows_provider_response(qtbot):
    settings = Settings()
    local = FakeProvider("ollama", "qwen-test")
    cloud = FakeProvider("openai", "gpt-test", available=False)
    conversation = ConversationManager(AIRouter(settings, local, cloud), settings)
    window = MainWindow(settings, conversation, local, cloud)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(window.worker.isRunning)
    qtbot.waitUntil(lambda: window.connection_status.text() != "◌  CONNECTING")
    window.nav_buttons["chat"].click()
    window.chat_input.setText("Hello, Caraxes")
    window.send_button.click()

    qtbot.waitUntil(
        lambda: any("Reply from ollama" in text for text in _visible_text(window)),
        timeout=3000,
    )
    assert local.calls
    assert not cloud.calls
    assert any("OLLAMA" in text and "qwen-test" in text for text in _visible_text(window))
    window.close()
    assert not window.worker.isRunning()


def test_ai_work_runs_in_background_without_blocking_qt(qtbot):
    conversation = FakeConversation(delay=0.25)
    window, _, _, _, _ = _create_window(qtbot, conversation=conversation)
    window.nav_buttons["chat"].click()
    window.chat_input.setText("Keep the interface responsive")
    window.send_button.click()

    qtbot.waitUntil(lambda: window.assistant_status.text().startswith("THINKING"))
    qtbot.waitUntil(
        lambda: any("A mocked response" in text for text in _visible_text(window)),
        timeout=3000,
    )
    assert conversation.messages == ["Keep the interface responsive"]
    window.close()


def test_provider_failure_is_displayed_without_exposing_exception_details(qtbot):
    conversation = FakeConversation(failure=RuntimeError("secret prompt data"))
    window, _, _, _, _ = _create_window(qtbot, conversation=conversation)
    window.nav_buttons["chat"].click()
    window.chat_input.setText("Trigger a provider failure")
    window.send_button.click()

    qtbot.waitUntil(
        lambda: any("could not complete this request" in text for text in _visible_text(window)),
        timeout=3000,
    )
    assert not any("secret prompt data" in text for text in _visible_text(window))
    assert window.assistant_status.text().startswith("ERROR")
    window.close()


def test_router_failure_message_and_provider_status_are_displayed(qtbot):
    result = AIResponse(
        text="",
        provider="ollama",
        model="qwen-test",
        routing_reason="privacy_local",
        success=False,
        error="On-device AI is unavailable. This request was not sent to a cloud provider.",
    )
    window, _, _, _, _ = _create_window(
        qtbot,
        conversation=FakeConversation(result=result),
        local=FakeProvider("ollama", "qwen-test", available=False),
        cloud=FakeProvider("openai", "gpt-test", available=False),
    )
    window._on_provider_status(
        {
            "ollama": {"available": False, "model": "qwen-test"},
            "openai": {"available": False, "configured": False, "model": "gpt-test"},
        }
    )
    assert "OFFLINE" in window._status_labels["ollama"].text()
    assert "NOT SET" == window._status_labels["openai_settings"].text()

    window.nav_buttons["chat"].click()
    window.chat_input.setText("private request")
    window.send_button.click()
    qtbot.waitUntil(
        lambda: any("not sent to a cloud provider" in text for text in _visible_text(window)),
        timeout=3000,
    )
    assert "NO PROVIDERS" in window.connection_status.text()
    window.close()


def test_worker_cancels_active_request_when_window_closes(qtbot):
    conversation = FakeConversation(delay=10)
    window, _, _, _, _ = _create_window(qtbot, conversation=conversation)
    window.nav_buttons["chat"].click()
    window.chat_input.setText("Cancel when closing")
    window.send_button.click()
    qtbot.waitUntil(lambda: window.assistant_status.text().startswith("THINKING"))

    window.close()

    assert not window.worker.isRunning()


def test_voice_chat_transcribes_locally_then_uses_existing_ai_router(qtbot):
    settings = Settings()
    local = FakeProvider("ollama", "qwen-test")
    cloud = FakeProvider("openai", "gpt-test")
    router = RecordingRouter(settings, local, cloud)
    conversation = ConversationManager(router, settings)
    window, _, _, _, playback = _create_window(
        qtbot,
        conversation=conversation,
        local=local,
        cloud=cloud,
        transcript="Debug this complex Python traceback",
    )
    window.nav_buttons["chat"].click()
    window.mic_button.click()
    qtbot.waitUntil(lambda: window._voice_state == "listening")
    window.mic_button.click()

    qtbot.waitUntil(lambda: bool(local.calls), timeout=3000)
    qtbot.waitUntil(
        lambda: any("Reply from ollama" in text for text in _visible_text(window)),
        timeout=3000,
    )
    assert local.calls[-1][-1].content == "Debug this complex Python traceback"
    assert any(
        "Debug this complex Python traceback" in text for text in _visible_text(window)
    )
    assert not cloud.calls
    assert router.request_options[-1]["allow_cloud"] is False
    qtbot.waitUntil(lambda: playback.started, timeout=3000)
    window.close()


def test_mute_and_unmute_controls_stop_offline_playback(qtbot):
    window, _, _, _, playback = _create_window(qtbot)
    window._voice_worker.speak("A response that should be spoken locally.")
    qtbot.waitUntil(lambda: playback.started, timeout=3000)
    window.mute_button.click()
    assert window._muted
    assert window.mute_button.text().endswith("Unmute")
    qtbot.waitUntil(lambda: playback.stop_requested)

    window.mute_button.click()
    assert not window._muted
    assert window.mute_button.text().endswith("Mute")
    window.close()


def test_wake_word_toggle_updates_status_and_stops_monitoring(qtbot):
    class ControllableWakeDetector:
        def __init__(self):
            self.calls = 0
            self.started = threading.Event()
            self.stopped_calls = 0
            self.stopped = threading.Event()

        def wait_for_wake_word(self, stop_event):
            self.calls += 1
            self.started.set()
            while not stop_event.wait(0.01):
                pass
            self.stopped_calls += 1
            self.stopped.set()
            return False

    detector = ControllableWakeDetector()
    voice = VoiceWorker(
        FakeMicrophone(),
        FakeTranscriber(),
        FakeSynthesizer(),
        FakePlayback(),
        wake_detector=detector,
    )
    window, _, _, _, _ = _create_window(qtbot, voice_worker=voice)
    assert window.wake_word_status.text() == "Disabled"

    window.wake_word_toggle.click()
    qtbot.waitUntil(detector.started.is_set, timeout=3000)
    qtbot.waitUntil(
        lambda: window.wake_word_status.text()
        == 'Standby – listening for "Hey CARAXES"',
        timeout=3000,
    )

    window.wake_word_toggle.click()
    qtbot.waitUntil(lambda: detector.stopped_calls == 1, timeout=3000)
    qtbot.waitUntil(lambda: window.wake_word_status.text() == "Disabled")
    assert not voice.wake_word_enabled
    assert not window.wake_word_toggle.isChecked()
    window.close()


def test_wake_word_detector_receives_configured_local_services(monkeypatch, qtbot):
    settings = Settings(
        wake_word_enabled=True,
        wake_word_phrase="Hey Caraxes",
        wake_word_buffer_seconds=2.0,
        vad_threshold=0.65,
        vad_silence_seconds=1.5,
    )
    vad = object()
    microphone = FakeMicrophone()
    transcriber = FakeTranscriber()
    class BlockingWake:
        def __init__(self):
            self.started = threading.Event()
            self.stopped = threading.Event()

        def wait_for_wake_word(self, stop_event):
            self.started.set()
            stop_event.wait(3)
            self.stopped.set()
            return False

    wake = BlockingWake()
    captured = {}
    monkeypatch.setattr(main_window_module, "SoundDeviceMicrophone", lambda **kwargs: microphone)
    monkeypatch.setattr(
        main_window_module, "FasterWhisperTranscriber", lambda configured: transcriber
    )
    monkeypatch.setattr(main_window_module, "SileroVadDetector", lambda: vad)

    def create_wake_detector(mic, detector_vad, local_transcriber, **kwargs):
        captured.update(
            microphone=mic,
            vad=detector_vad,
            transcriber=local_transcriber,
            options=kwargs,
        )
        return wake

    monkeypatch.setattr(
        main_window_module,
        "VadWhisperWakeWordDetector",
        create_wake_detector,
    )
    monkeypatch.setattr(
        main_window_module, "create_synthesizer", lambda configured: FakeSynthesizer()
    )
    monkeypatch.setattr(
        main_window_module, "SoundDevicePlayback", lambda: FakePlayback()
    )

    local = FakeProvider("ollama", "qwen-test")
    cloud = FakeProvider("openai", "gpt-test", available=False)
    window = MainWindow(settings, FakeConversation(), local, cloud)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(wake.started.is_set, timeout=3000)

    assert captured == {
        "microphone": microphone,
        "vad": vad,
        "transcriber": transcriber,
        "options": {
            "phrase": "Hey Caraxes",
            "buffer_seconds": 2.0,
            "vad_threshold": 0.65,
        },
    }
    assert window._voice_worker._vad is vad
    assert window._voice_worker.wake_word_enabled
    assert window.wake_word_toggle.isChecked()
    assert window._voice_worker._vad_silence_seconds == 1.5
    window.close()
    assert wake.stopped.is_set()


def test_wake_word_initialization_failure_is_visible_and_disables_toggle(
    monkeypatch, qtbot
):
    def fail_initialization():
        raise RuntimeError("local model initialization failed")

    monkeypatch.setattr(
        main_window_module, "SileroVadDetector", fail_initialization
    )
    window = MainWindow(
        Settings(wake_word_enabled=True),
        FakeConversation(),
        FakeProvider("ollama", "qwen-test"),
        FakeProvider("openai", "gpt-test", available=False),
    )
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.mic_button.isEnabled())
    qtbot.waitUntil(lambda: "unavailable" in window.wake_word_status.text().lower())

    assert window.wake_word_status.text() == "Error / unavailable"
    assert not window.wake_word_toggle.isEnabled()
    assert not window.wake_word_toggle.isChecked()
    assert "unavailable" in window.voice_notice.text().lower()
    window.close()


def test_ai_errors_and_muted_responses_resume_wake_monitoring(qtbot):
    class TrackingVoiceWorker(VoiceWorker):
        def __init__(self):
            super().__init__(
                FakeMicrophone(), FakeTranscriber(), FakeSynthesizer(), FakePlayback()
            )
            self.resume_calls = 0

        def resume_wake_word(self):
            self.resume_calls += 1
            return True

    voice = TrackingVoiceWorker()
    window, _, _, _, _ = _create_window(qtbot, voice_worker=voice)
    window._on_request_failed("AI request failed.")
    assert voice.resume_calls == 1

    window._on_response(
        AIResponse(
            text="No local provider.",
            provider=None,
            model=None,
            routing_reason="unavailable",
            success=False,
            error="AI unavailable.",
        )
    )
    assert voice.resume_calls == 2

    window._muted = True
    window._on_response(
        AIResponse(
            text="Muted response.",
            provider="ollama",
            model="test-model",
            routing_reason="local",
            success=True,
        )
    )
    assert voice.resume_calls == 3
    window.close()

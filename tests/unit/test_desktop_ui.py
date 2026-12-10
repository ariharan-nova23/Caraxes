import asyncio

from caraxes.ai.conversation import ConversationManager
from caraxes.ai.messages import AIResponse, ProviderReply
from caraxes.ai.routing import AIRouter
from caraxes.config import Settings
from caraxes.desktop.main_window import MainWindow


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

    async def send(self, message):
        self.messages.append(message)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failure:
            raise self.failure
        return self.result


def _create_window(
    qtbot,
    *,
    conversation=None,
    local=None,
    cloud=None,
):
    settings = Settings(openai_api_key=None)
    local = local or FakeProvider("ollama", "qwen-test")
    cloud = cloud or FakeProvider("openai", "gpt-test", available=False)
    conversation = conversation or FakeConversation()
    window = MainWindow(settings, conversation, local, cloud)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(window.chat_input.isEnabled)
    return window, conversation, local, cloud


def _visible_text(window):
    return [label.text() for label in window.findChildren(type(window.page_title))]


def test_main_window_initializes_dashboard_and_navigation(qtbot):
    window, _, _, _ = _create_window(qtbot)

    assert window.windowTitle() == "Caraxes — Personal AI"
    assert window.pages.count() == 5
    assert window.nav_buttons["home"].isChecked()
    assert not window.mic_button.isEnabled()
    assert not window.voice_button.isEnabled()
    assert "not implemented" in window.mic_button.toolTip().lower()

    window.nav_buttons["chat"].click()
    assert window.pages.currentWidget() is window.chat_page
    window.nav_buttons["memory"].click()
    assert window.pages.currentWidget() is window.memory_page
    window.nav_buttons["automation"].click()
    assert window.pages.currentWidget() is window.automation_page
    window.nav_buttons["settings"].click()
    assert window.pages.currentWidget() is window.settings_page

    window.close()
    assert not window.worker.isRunning()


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
    window, _, _, _ = _create_window(qtbot, conversation=conversation)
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
    window, _, _, _ = _create_window(qtbot, conversation=conversation)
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
    window, _, _, _ = _create_window(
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
    window, _, _, _ = _create_window(qtbot, conversation=conversation)
    window.nav_buttons["chat"].click()
    window.chat_input.setText("Cancel when closing")
    window.send_button.click()
    qtbot.waitUntil(lambda: window.assistant_status.text().startswith("THINKING"))

    window.close()

    assert not window.worker.isRunning()

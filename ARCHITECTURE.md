# Caraxes Architecture

## Goals and decisions

Caraxes is a Windows 10/11 desktop assistant with text and voice as primary
interaction modes. The design keeps the desktop shell, user interface,
application orchestration, AI providers, speech, persistence, and system
actions in separate modules. Provider and platform details stay behind
interfaces so they can be replaced and tested independently.

The stack uses Python for services and the existing AI core, PySide6 Qt
Widgets for the native Windows desktop shell, OpenAI for cloud AI, and Ollama
for local AI. Checkpoint 3 uses native widgets rather than Qt WebEngine and an
HTML/JavaScript bridge: the dashboard does not need a browser surface, and
native widgets avoid adding a second UI-to-backend boundary. Checkpoint 4 adds
Faster-Whisper, Piper (with built-in Windows SAPI fallback), and sounddevice
for local/offline voice; SQLite remains planned for its later checkpoint.

Python 3.12 is the initial compatibility baseline. Python 3.13 support will
be verified against the selected Qt, speech, and native Windows dependencies
before it is declared supported.

## Component responsibilities

| Component | Responsibility |
| --- | --- |
| `desktop/` | Own the PySide6 application lifecycle and native Qt Widgets window. Keep widgets presentation-only; never execute model output as a system action. |
| `ui/` | Later hold optional frontend assets. Checkpoint 3 renders the presentation directly through the desktop widgets. |
| `app/` | Compose services, own startup/shutdown, and coordinate application-level lifecycle and cancellation. |
| `backend/` | Future home for application use cases such as notifications, independent of UI details. Checkpoint 3 sends chat from the presentation layer to the conversation manager directly. |
| `ai/` | Define provider contracts, provider selection, Ollama/OpenAI adapters, deterministic routing, normalized responses/errors, bounded in-memory conversation management, and trusted per-request identity metadata. Do not expose credentials to the UI. |
| `config/` | Load and validate environment and `.env` settings, apply safe defaults, and provide redacted configuration to services. |
| `speech/` | Capture microphone audio in memory, transcribe with the configured local Faster-Whisper model, and synthesize/play audio offline using Piper or built-in Windows SAPI. Keep model loading lazy and all blocking audio/model work off the UI thread. |
| `automation/` | Later implement narrowly scoped, allow-listed actions, permission/confirmation gates, audit events, and a reliable stop/cancel path. It must not execute arbitrary AI-generated shell commands. |
| `system/` | Later provide explicit Windows integrations such as application launch and system status, with permission checks and clear error reporting. |
| `web/` | Later encapsulate approved internet search/retrieval providers and their network policy. |
| `memory/` | Later implement opt-in SQLite repositories, retention/deletion controls, and migrations. |
| `tests/` | Hold unit, integration, and UI tests, grouped by the boundaries and behaviors they verify. |

The AI and configuration boundaries are implemented in Checkpoint 2.
`desktop/` is implemented in Checkpoint 3; `speech/` is implemented in
Checkpoint 4. `ui/`, `automation/`, `system/`, `web/`, and `memory/` remain
placeholders or future boundaries.

## Folder structure

```text
caraxes/
|-- .env.example
|-- .gitignore
|-- ARCHITECTURE.md
|-- CHANGELOG.md
|-- DEVELOPMENT_STATUS.md
|-- README.md
|-- pyproject.toml
|-- src/
|   `-- caraxes/
|       |-- __init__.py
|       |-- ai/
|       |   |-- conversation.py
|       |   |-- exceptions.py
|       |   |-- messages.py
|       |   |-- ollama_provider.py
|       |   |-- openai_provider.py
|       |   |-- providers.py
|       |   `-- routing.py
|       |-- config/
|       |   `-- settings.py
|       |-- desktop/
|       |   |-- __init__.py
|       |   |-- ai_core.py
|       |   |-- app.py
|       |   |-- main_window.py
|       |   |-- theme.py
|       |   `-- worker.py
|       |-- speech/
|       |   |-- errors.py
|       |   |-- microphone.py
|       |   |-- piper.py
|       |   |-- protocols.py
|       |   |-- sapi.py
|       |   |-- transcriber.py
|       |   |-- tts.py
|       |   |-- wav.py
|       |   `-- worker.py
|       |-- app/
|       |-- automation/
|       |-- backend/
|       |-- memory/
|       |-- system/
|       |-- ui/
|       `-- web/
`-- tests/
    |-- integration/
    `-- unit/
        |-- test_ai_routing.py
        |-- test_conversation.py
        |-- test_desktop_ui.py
        |-- test_ollama_provider.py
        |-- test_openai_provider.py
        |-- test_voice_services.py
        `-- test_settings.py
```

The app, backend, and later-feature directories and integration-test
directory are placeholders. Automation, web, and memory behavior is not
implemented in Checkpoint 4.

## Communication flow

1. The native Qt Widgets chat page accepts text through the presentation-facing
   `AIWorker`; voice controls invoke a separate `VoiceWorker`. No WebChannel or
   general-purpose bridge is exposed.
2. `VoiceWorker` captures mono 16 kHz audio in memory through sounddevice,
   transcribes it with Faster-Whisper, then emits recognized text to the UI.
   The UI submits that text through the same conversation manager as typed
   input, with cloud routing and cloud fallback explicitly disabled for that
   request.
3. Typed requests continue through the existing automatic privacy/complexity
   router and may use its established provider fallback. Voice requests are
   local-only; if Ollama is unavailable, the UI displays a provider error
   without sending the transcript to OpenAI.
4. The conversation manager supplies the Caraxes system instruction and
   bounded, in-memory history. The `AIWorker` runs its asyncio event loop on a
   dedicated `QThread`; provider adapters use Ollama's local HTTP API or the
   official OpenAI SDK as selected by the router.
5. Provider replies and sanitized failures use a shared response type. The
   UI displays the response and sends it to the local speech synthesizer
   (Piper with automatic Windows SAPI fallback in `auto` mode) unless muted.
   Microphone capture, transcription, synthesis, and playback never block the
   UI thread and can be stopped/cancelled.
6. Audio buffers and synthesized WAV data are held in memory and discarded;
   the application does not persist recordings. Voice models are loaded only
   from configured local paths and are never downloaded by the application.
   Model installation itself requires a user-initiated internet download.
7. Memory, web search, and Windows actions remain future integrations behind
   their own service boundaries.

For each generation attempt, the router adds a separate system message with
the configured primary local engine/model and the selected provider/model and
execution location for that specific attempt. Fallback therefore updates the
identity metadata too. Model identifiers come from provider metadata; the
known `qwen2.5:3b` identifier is additionally labeled `Qwen 2.5 3B`, while
other model IDs are shown as configured rather than guessed. This metadata
contains no API credentials or conversation contents.

Provider and future automation work must not run on the UI thread. Worker
shutdown cancels pending coroutines and closes provider clients.

## Configuration and secrets

Configuration is loaded through `Settings.from_env()`, validated, and passed
explicitly to services. Keep non-secret settings (routing preference, model
names, local endpoint, log level, and data directory) separate from secrets
(API keys). Reject invalid settings with an actionable error; do not silently
substitute an unintended provider or endpoint.

Environment variables:

| Variable | Purpose | Secret? |
| --- | --- | --- |
| `CARAXES_ENV` | Runtime environment, such as `development` or `production` | No |
| `CARAXES_LOG_LEVEL` | Application log verbosity | No |
| `CARAXES_DATA_DIR` | Optional override for the per-user data directory | No |
| `CARAXES_ROUTING_PREFERENCE` | `automatic`, `local`, or `cloud` preference | No |
| `OPENAI_API_KEY` | OpenAI authentication | **Yes** |
| `OPENAI_MODEL` | Selected OpenAI model | No |
| `OLLAMA_BASE_URL` | Local Ollama endpoint | No |
| `OLLAMA_MODEL` | Selected Ollama model | No |
| `CARAXES_PROVIDER_TIMEOUT_SECONDS` | Provider request timeout | No |
| `CARAXES_MAX_HISTORY_MESSAGES` | In-memory history limit | No |
| `CARAXES_MAX_CONTEXT_CHARS` | Provider context size limit | No |
| `CARAXES_WHISPER_MODEL_PATH` | Local Faster-Whisper model directory | No |
| `CARAXES_WHISPER_DEVICE` | Faster-Whisper execution device (`cpu` or `cuda`) | No |
| `CARAXES_WHISPER_COMPUTE_TYPE` | Faster-Whisper precision mode | No |
| `CARAXES_TTS_BACKEND` | Offline TTS backend (`auto`, `piper`, or `sapi`) | No |
| `CARAXES_PIPER_VOICE_PATH` | Local Piper `.onnx` voice model path | No |
| `CARAXES_MAX_RECORDING_SECONDS` | Maximum in-memory recording duration | No |

`Settings.from_env()` reads `.env` when present and overlays process
environment values. `.env.example` contains no credentials. A developer may
use an untracked `.env` for local work; it must never be committed. The
settings representation and routing logs do not include secret values or
prompt contents. Routing logs contain only provider/model, a coarse route
reason code, and fallback status. Production secrets should be obtained
through an OS-protected credential store or another explicitly approved
secure mechanism rather than persisted in plaintext configuration.

The Ollama endpoint is restricted to `localhost` or a loopback IP so that
content routed as local cannot be sent to a remote host by configuration.

## Security and reliability boundaries

- Treat UI messages, provider output, and model-generated content as untrusted
  input.
- Do not offer a generic shell execution tool to the AI. Future actions must
  be narrowly allow-listed, validated, permission-gated, and cancellable.
- Require confirmation before destructive or sensitive operations; never
  access, modify, delete, or upload personal files without permission.
- Keep secrets out of the web UI, logs, source control, and crash reports.
- Use explicit timeouts, cancellation, and user-visible errors for network
  and background operations.
- Store persistent memory only with user consent and provide a deletion path.

## Testing strategy

- **Unit tests:** test pure validation, configuration, orchestration, and
  policy logic in isolation. Mock provider and Windows boundaries; never
  require a live API key or network.
- **Provider contract tests:** exercise Ollama's HTTP API with
  `httpx.MockTransport` and OpenAI with mocked official SDK calls. Cover
  message history, configured model selection, availability, malformed
  responses, timeouts, and authentication errors without network access or
  credentials.
- **Persistence tests:** use temporary SQLite databases and verify migrations,
  consent behavior, and retention/deletion once memory is implemented.
- **Desktop/UI tests:** exercise widget initialization, navigation, message
  rendering, provider status, and worker behavior using Qt's offscreen
  platform; include Windows UI smoke tests when native behavior is involved.
- **Integration tests:** test service composition with local or mocked
  dependencies; do not require cloud credentials in routine CI.
- **Security checks:** test denied/unconfirmed sensitive actions, cancellation,
  input validation, and secret redaction.
- **CI:** target Windows and the supported Python versions. Run formatting,
  linting, type checks, and focused tests for each change; add broader
  integration and packaging checks in later checkpoints.

Checkpoint 2 tests cover provider adapters, availability, automatic
local/cloud routing, privacy safeguards, fallback, settings validation, and
conversation history/context bounds. Checkpoint 3 adds mocked desktop and
background-worker tests. Checkpoint 4 adds mocked microphone, local
transcription, offline synthesis, playback, cancellation, and voice-to-AI
integration tests. The full suite runs without a live Ollama server, OpenAI
API key, microphone, or downloaded speech models.

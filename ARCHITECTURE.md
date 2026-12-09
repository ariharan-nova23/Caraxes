# Caraxes Architecture

## Goals and decisions

Caraxes is a Windows 10/11 desktop assistant with text and voice as primary
interaction modes. The design keeps the desktop shell, user interface,
application orchestration, AI providers, speech, persistence, and system
actions in separate modules. Provider and platform details stay behind
interfaces so they can be replaced and tested independently.

The proposed stack is retained: Python for the application and services;
PySide6 and Qt WebEngine for the Windows desktop shell; HTML, CSS, and
JavaScript for the interface; OpenAI for cloud AI; Ollama for local AI;
Faster-Whisper for speech recognition; Edge TTS for speech generation; and
SQLite for persistent memory. No stack change is being made in Checkpoint 1.

Python 3.12 is the initial compatibility baseline. Python 3.13 support will
be verified against the selected Qt, speech, and native Windows dependencies
before it is declared supported.

## Component responsibilities

| Component | Responsibility |
| --- | --- |
| `desktop/` | Own the PySide6 application lifecycle and Qt WebEngine window. Configure a local-only UI origin and expose a narrow, typed Qt WebChannel bridge. |
| `ui/` | Hold HTML, CSS, and JavaScript for presentation and user interaction. Send user-intent messages through the bridge; never call providers, access local files, or run commands directly. |
| `app/` | Compose services, own startup/shutdown, and coordinate application-level lifecycle and cancellation. |
| `backend/` | Implement use cases such as conversation requests and notifications. Validate bridge input and coordinate services without depending on UI implementation details. |
| `ai/` | Define provider contracts, provider selection, and adapters for Ollama and OpenAI. Normalize responses and provider errors; do not expose credentials to the UI. |
| `config/` | Load and validate settings, apply safe defaults, and provide redacted configuration to services. |
| `speech/` | Later host speech capture/transcription and speech synthesis behind cancellable service interfaces. Speech work must not block the UI thread. |
| `automation/` | Later implement narrowly scoped, allow-listed actions, permission/confirmation gates, audit events, and a reliable stop/cancel path. It must not execute arbitrary AI-generated shell commands. |
| `system/` | Later provide explicit Windows integrations such as application launch and system status, with permission checks and clear error reporting. |
| `web/` | Later encapsulate approved internet search/retrieval providers and their network policy. |
| `memory/` | Later implement opt-in SQLite repositories, retention/deletion controls, and migrations. |
| `tests/` | Hold unit, integration, and UI tests, grouped by the boundaries and behaviors they verify. |

These are planned boundaries, not claims that the corresponding services
already exist. Checkpoint 1 creates only package and directory scaffolding.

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
|       |-- app/
|       |-- automation/
|       |-- backend/
|       |-- config/
|       |-- desktop/
|       |-- memory/
|       |-- speech/
|       |-- system/
|       |-- ui/
|       `-- web/
`-- tests/
    |-- integration/
    `-- unit/
```

The empty module and test directories are placeholders. Source files and
dependencies will be added only when their checkpoint is authorized.

## Communication flow

1. The user interacts with the HTML/JavaScript UI hosted by the PySide6
   desktop shell.
2. The UI sends a structured request over the narrow Qt WebChannel bridge.
   The bridge validates the request shape and forwards it to a backend use
   case; it is not a general-purpose Python or operating-system API.
3. The backend coordinates the appropriate service asynchronously and
   supports cancellation for work that may take time.
4. For a conversation, the AI orchestration layer selects an explicitly
   configured provider and invokes its adapter. Local requests go to the
   configured Ollama endpoint; cloud requests use the OpenAI adapter and
   obtain credentials only from trusted configuration.
5. Normalized results or explicit errors return through the backend and
   bridge to the UI. The UI never receives provider credentials.
6. Speech, memory, web search, and Windows actions will follow the same
   service-boundary pattern when their checkpoints are approved. Sensitive
   actions require explicit user confirmation before execution.

The WebEngine surface should load only the packaged local UI, use a restrictive
Content Security Policy, and expose only the bridge methods the UI needs.
Provider and automation work must not run on the UI thread.

## Configuration and secrets

Configuration is loaded once at startup, validated, and passed explicitly to
services. Keep non-secret settings (selected provider, model names, local
endpoint, log level, and data directory) separate from secrets (API keys).
Reject invalid settings with an actionable error; do not silently substitute
an unintended provider or endpoint.

Planned environment variables (names are reserved; unused values have no
effect until their owning checkpoint implements them):

| Variable | Purpose | Secret? |
| --- | --- | --- |
| `CARAXES_ENV` | Runtime environment, such as `development` or `production` | No |
| `CARAXES_LOG_LEVEL` | Application log verbosity | No |
| `CARAXES_DATA_DIR` | Optional override for the per-user data directory | No |
| `CARAXES_AI_PROVIDER` | Explicit provider selection, such as `ollama` or `openai` | No |
| `OPENAI_API_KEY` | OpenAI authentication | **Yes** |
| `OPENAI_MODEL` | Selected OpenAI model | No |
| `OLLAMA_BASE_URL` | Local Ollama endpoint | No |
| `OLLAMA_MODEL` | Selected Ollama model | No |

`.env.example` contains placeholders only. A developer may use an untracked
`.env` for local work; it must never be committed. Do not print secret values
in logs, exceptions, diagnostics, or UI messages. Production secrets should
be obtained through an OS-protected credential store or another explicitly
approved secure mechanism rather than persisted in plaintext configuration.
Per-user data should live under the Windows user profile by default, not in
the repository.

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
- **Provider contract tests:** check normalized success, timeout, malformed
  response, and error behavior against mocked HTTP boundaries. Use a local
  Ollama instance only in opt-in integration checks.
- **Persistence tests:** use temporary SQLite databases and verify migrations,
  consent behavior, and retention/deletion once memory is implemented.
- **Desktop/UI tests:** exercise bridge validation and UI behavior using Qt's
  offscreen test mode where possible; include Windows UI smoke tests when
  native behavior is involved.
- **Integration tests:** test service composition with local or mocked
  dependencies; do not require cloud credentials in routine CI.
- **Security checks:** test denied/unconfirmed sensitive actions, cancellation,
  input validation, and secret redaction.
- **CI:** target Windows and the supported Python versions. Run formatting,
  linting, type checks, and focused tests for each change; add broader
  integration and packaging checks in later checkpoints.

No behavior tests are present yet because Checkpoint 1 adds no runtime
behavior.

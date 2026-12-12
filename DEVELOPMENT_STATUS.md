# Caraxes Development Status

Last updated: 2026-12-11

Only the currently authorized checkpoint may be implemented. Checkpoint 4 is
complete; later checkpoints remain gated on explicit user approval.

| # | Checkpoint | Status | Scope |
| --- | --- | --- | --- |
| 1 | Project architecture and foundation | **Complete** | Architecture, module responsibilities, folder scaffold, configuration and testing strategy, initial documentation |
| 2 | Core AI engine and hybrid provider integration | **Complete** | AI contracts, orchestration, local Ollama and cloud OpenAI integration |
| 3 | Desktop user interface | **Complete** | Native PySide6 desktop shell, dashboard, chat interface, and asynchronous AI integration |
| 4 | Voice intelligence | **Complete** | Local speech recognition and offline speech synthesis |
| 5 | Wake-word detection | Not started | Wake-word support and listening controls |
| 6 | Windows system control | Not started | Permission-gated Windows operations |
| 7 | Internet intelligence | Not started | Web search and retrieval |
| 8 | Long-term memory | Not started | Consent-based SQLite memory |
| 9 | Automation engine | Not started | Confirmed, cancellable multi-step automation |
| 10 | Advanced personal assistant features | Not started | Reminders, notifications, and additional assistant capabilities |
| 11 | Security and optimization | Not started | Security hardening, privacy, and performance work |
| 12 | Final integration, testing and Windows deployment | Not started | End-to-end verification and Windows packaging |

## Checkpoint 1 completion

- Inspected the workspace and available development environment.
- Recorded the Caraxes architecture and boundaries in `ARCHITECTURE.md`.
- Added the initial Python package and placeholder module/test directories.
- Added project setup, environment-variable, and testing guidance.
- Added a secret-free `.env.example` and Git ignore rules.
- Updated the project README and created the changelog.
- Verified Python compilation and package import, project metadata, all 12
  checkpoint entries, expected scaffold paths, and documentation whitespace.
- Ran `git diff --check` successfully.

## Checkpoint 2 completion

- Added validated environment and `.env` configuration, including a
  loopback-only Ollama endpoint and secret-redacted settings representation.
- Added provider-neutral messages, response types, provider protocol, and
  sanitized provider exceptions.
- Implemented async Ollama HTTP and official OpenAI SDK adapters, with
  configured-model availability checks, timeouts, authentication/rate-limit
  handling, and normalized responses.
- Implemented deterministic privacy-first routing, automatic local/cloud
  selection, explicit sensitive-cloud permission, and safe provider fallback.
- Implemented an in-memory conversation manager with Caraxes system
  instructions, message-role validation, history/context bounds, and reset.
- Added mocked unit tests for providers, availability, routing, privacy,
  fallback, configuration, and conversation behavior.
- Updated setup, Ollama installation, model, API cost, and library usage
  documentation.
- Verified all 34 unit tests pass, Python compilation succeeds, and
  `git diff --check` passes.

## Checkpoint 3 completion

- Implemented the native PySide6 Qt Widgets desktop shell with a dark
  charcoal/cyan theme, animated AI core, dashboard, navigation, provider
  status, chat, Settings, and Memory/Automation placeholders.
- Connected chat to the existing `ConversationManager` and `AIRouter`; the
  UI does not make provider-selection decisions or display credentials.
- Added a dedicated asyncio event-loop worker thread for provider requests and
  availability checks. The input stays responsive, pending requests can be
  cancelled on close, and provider clients are closed during shutdown.
- Added explicit disabled placeholders for microphone and voice playback.
  No recording, speech recognition, or synthesis was added.
- Added Qt tests for initialization, navigation, provider routing, status,
  failure display, background responsiveness, and request cancellation.
- Documented desktop installation and launch commands.
- Verified all 40 Checkpoint 1–3 tests, Python compilation, application
  startup smoke test, and `git diff --check`.

## Identity refinement

- Added per-attempt provider/model/execution identity metadata, preserving
  dynamic model selection and accurate local/cloud execution claims,
  including provider fallback.
- Added mocked identity tests for the assistant name, Ollama, model changes,
  and execution location. This refinement does not advance the checkpoint
  sequence or implement Checkpoint 4.

## Checkpoint 4 completion

- Added bounded, in-memory microphone capture using sounddevice and local
  Faster-Whisper transcription. Audio is not saved and model loading is lazy;
  no model download occurs automatically.
- Added offline Piper synthesis with automatic built-in Windows SAPI fallback
  and sounddevice playback, including mute and stop controls, local voice
  status, and actionable missing-model/device errors.
- Added a dedicated voice worker for microphone, transcription, synthesis,
  and playback work, keeping the UI thread responsive. Capture and playback
  can be stopped; an in-progress Faster-Whisper inference cannot be interrupted
  inside the native model call, though its result is discarded during shutdown.
- Connected recognized speech to the existing conversation manager and
  router. Voice requests explicitly disable cloud selection and fallback,
  even for complex transcripts. Typed conversation routing remains automatic.
- Added local voice configuration, manual model installation/storage
  instructions, privacy and network disclosures, and mocked service/UI tests.
- Verified all 62 tests pass, Python compilation succeeds, and
  `git diff --check` passes. Desktop launch smoke verification is pending.

Wake-word detection, Windows controls, internet search, automation, and
persistent memory have not been implemented.

## Next authorization gate

Wait for explicit user approval before beginning Checkpoint 5.

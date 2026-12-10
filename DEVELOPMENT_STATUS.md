# Caraxes Development Status

Last updated: 2026-12-09

Only the currently authorized checkpoint may be implemented. Checkpoint 2
requires explicit user approval; later checkpoints remain gated in sequence.

| # | Checkpoint | Status | Scope |
| --- | --- | --- | --- |
| 1 | Project architecture and foundation | **Complete** | Architecture, module responsibilities, folder scaffold, configuration and testing strategy, initial documentation |
| 2 | Core AI engine and hybrid provider integration | **Complete** | AI contracts, orchestration, local Ollama and cloud OpenAI integration |
| 3 | Desktop user interface | Not started | PySide6/Qt WebEngine shell and frontend |
| 4 | Voice intelligence | Not started | Speech recognition and synthesis |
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

No desktop UI, speech service, wake-word detection, Windows control,
internet search, automation, or persistent memory has been implemented.

## Next authorization gate

Wait for explicit user approval before beginning Checkpoint 3.

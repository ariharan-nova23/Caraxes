# Changelog

Notable project changes are recorded here. This project has not yet made a
runtime release.

## [Unreleased]

- Established the Caraxes architecture, module boundaries, and checkpoint
  tracking.
- Added initial project setup and testing documentation.
- Added Python package and test-directory scaffolding.
- Implemented the async Ollama and OpenAI providers, privacy-first automatic
  routing with safe fallback, validated configuration, and bounded in-memory
  conversation management.
- Added provider, routing, privacy, configuration, and conversation unit tests
  using mocked external services.
- Added the native PySide6 dashboard and chat UI, asynchronous AI worker,
  provider status panels, and disabled voice placeholders.
- Added Qt UI and worker tests, plus desktop launch and installation
  instructions.
- Added CARAXES identity instructions with runtime provider/model/execution
  metadata supplied per request, including accurate identity after fallback
  or a configured model change.
- Added mocked identity tests for the assistant name, Ollama/local model,
  changed model IDs, and cloud-versus-local execution.
- Added local Faster-Whisper speech recognition, in-memory microphone capture,
  offline Piper synthesis with built-in Windows SAPI fallback, sounddevice
  playback, and background voice processing with recording/playback stop
  controls.
- Connected voice transcripts to the existing conversation manager with
  per-request cloud routing and fallback disabled, preserving typed-chat
  routing and preventing silent cloud transmission of recognized speech.
- Added voice model path/device/recording configuration, manual model download
  and storage guidance, microphone privacy disclosures, and mocked voice/UI
  tests.

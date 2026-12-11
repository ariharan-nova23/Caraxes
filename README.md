# Caraxes

Caraxes is a planned hybrid AI personal assistant for Windows 10/11. The
current implementation includes a native PySide6 desktop dashboard and chat
interface, plus local Ollama and cloud OpenAI adapters, deterministic
privacy-first routing, provider fallback, and bounded in-memory conversations.

Development is checkpoint-based. Checkpoints 1, 2, and 3 are complete. An
identity refinement supplies accurate runtime provider/model information to
the assistant; all later capabilities remain gated on explicit approval.

## Project documents

- [Architecture](ARCHITECTURE.md) describes module boundaries, routing,
  configuration, and security decisions.
- [Development status](DEVELOPMENT_STATUS.md) tracks all 12 checkpoints.
- [Changelog](CHANGELOG.md) records project changes.

## Requirements and installation

- Windows 10 or 11
- Python 3.12 (the supported baseline)
- Git
- PySide6 is installed automatically as a project dependency
- Ollama for local inference (optional to install while developing; required
  for local responses)
- An OpenAI API key only if you choose to use cloud inference

Create a virtual environment and install the project and test dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The runtime dependencies include PySide6 Qt Widgets for the desktop shell,
`httpx` for async Ollama HTTP calls, `openai` for the official OpenAI Python
SDK, and `python-dotenv` for optional local `.env` configuration.
`pytest` and `pytest-qt` are installed as development extras.

## Launch the desktop application

After installation, run:

```powershell
caraxes
```

Alternatively, run the module directly:

```powershell
python -m caraxes.desktop.app
```

The interface opens even if Ollama is not installed/running or no OpenAI key
is configured; provider availability is shown in the dashboard and Settings.
Chat requests run on a background asyncio worker so the window remains
responsive. Closing the window cancels pending requests and shuts down the
provider clients.

### Local AI with Ollama

1. Install Ollama for Windows from [ollama.com/download/windows](https://ollama.com/download/windows).
2. Download the default lightweight model:

   ```powershell
   ollama pull qwen2.5:3b
   ```

3. Keep the Ollama app/server running. Check the installed model with
   `ollama list`. The engine checks both the local server and configured
   model before selecting Ollama.

`qwen2.5:3b` is a small starting model intended to be practical on a Windows
laptop with 16 GB of RAM; actual speed and memory use depend on quantization
and available CPU/GPU. Change it with `OLLAMA_MODEL`.

### Optional OpenAI cloud AI

Set `OPENAI_API_KEY` in an ignored local `.env` file or in the process
environment. Set `OPENAI_MODEL` to an API model available to your account.
The default model can be changed through configuration. **OpenAI API use may
incur charges separate from a ChatGPT subscription**; check
[OpenAI API pricing](https://openai.com/api/pricing/) before enabling cloud
requests.

## Configuration

Copy `.env.example` to `.env` and edit the settings you need. Environment
variables override values from `.env`; keys are never included in the settings
representation or application routing logs. Do not commit `.env` or paste
secrets into source files.

| Variable | Default | Description |
| --- | --- | --- |
| `CARAXES_ROUTING_PREFERENCE` | `automatic` | `automatic`, `local`, or `cloud`; a preference, not a privacy bypass |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint; restricted to loopback addresses |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local model installed in Ollama |
| `OPENAI_API_KEY` | Unset | Secret required for cloud inference |
| `OPENAI_MODEL` | `gpt-4o-mini` | Configurable OpenAI API model |
| `CARAXES_PROVIDER_TIMEOUT_SECONDS` | `30` | Provider request timeout |
| `CARAXES_MAX_HISTORY_MESSAGES` | `20` | Maximum in-memory user/assistant messages |
| `CARAXES_MAX_CONTEXT_CHARS` | `24000` | Maximum characters in a provider context |

CARAXES identifies itself as a personal AI assistant. For every generation
attempt, it receives the primary local engine/model and the actual provider,
model, and execution location selected for that response. This includes
fallback attempts; changing the configured model changes the supplied
identity. The model identifier `qwen2.5:3b` is displayed as Qwen 2.5 3B.

Sensitive conversations are routed to Ollama even when cloud is preferred.
Cloud processing of sensitive content requires the caller to explicitly pass
`allow_sensitive_cloud=True`; a routing preference alone cannot grant that
permission. If local inference is unavailable, sensitive content is not sent
to the cloud. The privacy detector uses lightweight patterns and is not a
guarantee that all sensitive data will be recognized.

## Testing

Run the unit suite without a running Ollama server or a real API key:

```powershell
python -m pytest -q
```

Provider tests use mocked HTTP transports and mocked OpenAI SDK calls. Qt UI
tests run using the offscreen platform and do not require a live AI provider.

## Core library example

The AI core can also be composed directly by another Python application:

```python
import asyncio

from caraxes.ai import AIRouter, ConversationManager
from caraxes.ai.ollama_provider import OllamaProvider
from caraxes.ai.openai_provider import OpenAIProvider
from caraxes.config import Settings


async def main():
    settings = Settings.from_env()
    ollama = OllamaProvider(settings)
    openai = OpenAIProvider(settings)
    conversation = ConversationManager(
        AIRouter(settings, ollama, openai),
        settings,
    )
    try:
        response = await conversation.send("Hello, Caraxes.")
        if response.success:
            print(response.text)
        else:
            print(response.error)
    finally:
        await ollama.aclose()
        await openai.aclose()


asyncio.run(main())
```

Voice buttons in the chat are intentionally disabled placeholders for a
future checkpoint. Memory and automation navigation are placeholders and do
not perform or persist actions.

## Current scope

Implemented: AI provider interfaces and adapters, availability checks,
automatic privacy-first routing, provider fallback, and bounded in-memory
conversation context.

Not implemented: voice recording/synthesis, wake-word detection, Windows
controls, automation, web search, or persistent memory.

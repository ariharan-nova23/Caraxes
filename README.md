# Caraxes

Caraxes is a planned hybrid AI personal assistant for Windows 10/11. The
current implementation includes a native PySide6 desktop dashboard and chat
interface, local voice input and offline speech output, local Ollama and cloud
OpenAI adapters, deterministic privacy-first routing, provider fallback, and
bounded in-memory conversations.

Development is checkpoint-based. Checkpoints 1–4 are complete. An identity
refinement supplies accurate runtime provider/model information to the
assistant; later capabilities remain gated on explicit approval.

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

Runtime dependencies include PySide6 Qt Widgets, `httpx` for async Ollama
HTTP calls, `openai` for the official OpenAI Python SDK, `python-dotenv`,
Faster-Whisper for local speech recognition, Piper for offline speech
synthesis, and `sounddevice`/NumPy for in-memory audio capture and playback.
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
responsive. Voice capture, transcription, synthesis, and playback run on a
separate background worker. Closing the window cancels pending work and shuts
down the provider clients.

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

### Local voice input and offline speech

Voice model files are **not downloaded automatically**. Install dependencies
using the commands above, then download the models explicitly. Voice inference
is local; microphone audio is held in memory only, limited to 30 seconds by
default, and is not written to disk. Voice chat also disables cloud routing
and cloud fallback per request, including for complex transcripts. If Ollama
is unavailable, CARAXES reports the error rather than sending recognized
speech to OpenAI.

1. Download the Faster-Whisper `base` model (about 145 MB):

   ```powershell
   python -c "from huggingface_hub import snapshot_download; from pathlib import Path; import os; snapshot_download(repo_id='Systran/faster-whisper-base', local_dir=Path(os.environ['LOCALAPPDATA'])/'Caraxes'/'models'/'faster-whisper-base')"
   ```

2. Optional: download the Piper `en_US-lessac-medium` voice (about 63 MB plus its
   small configuration file) from the
   [Piper voices model directory](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium):

   ```powershell
   $voiceDir = Join-Path $env:LOCALAPPDATA "Caraxes\voices"
   New-Item -ItemType Directory -Force $voiceDir | Out-Null
   $voiceUrl = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"
   Invoke-WebRequest "$voiceUrl/en_US-lessac-medium.onnx" -OutFile (Join-Path $voiceDir "en_US-lessac-medium.onnx")
   Invoke-WebRequest "$voiceUrl/en_US-lessac-medium.onnx.json" -OutFile (Join-Path $voiceDir "en_US-lessac-medium.onnx.json")
   ```

   The `.onnx` and adjacent `.onnx.json` files must remain together. Review
   the model/voice licenses on their download pages before use. If Piper is
   not installed or its native phonemizer library is blocked by Windows
   Application Control, `CARAXES_TTS_BACKEND=auto` (the default) automatically
   falls back to built-in offline Windows SAPI speech synthesis.

3. Keep the default paths, or set `CARAXES_WHISPER_MODEL_PATH`,
   `CARAXES_PIPER_VOICE_PATH`, and `CARAXES_TTS_BACKEND` (`auto`, `piper`, or
   `sapi`) in `.env`.
   The default model paths are `%LOCALAPPDATA%\Caraxes\models\faster-whisper-base`
   and `%LOCALAPPDATA%\Caraxes\voices\en_US-lessac-medium.onnx`.
4. Start Ollama and the desktop app. In Chat, select **Start listening**, speak,
   then select **Stop listening**. The recognized text is sent through the
   existing AI router with cloud access disabled. **Mute** disables response
   speech; **Stop speaking** stops current playback.

The first manual model download requires internet. Once downloaded, recognition
and synthesis use the local model files and do not need a speech-service
connection. Windows microphone privacy permission and a working input/output
device are required. If audio is unavailable, the UI displays an actionable
error. Faster-Whisper defaults to CPU/int8; GPU acceleration can be selected
with configuration on a compatible installation.
An in-progress Faster-Whisper inference cannot be interrupted mid-call; closing
the application cancels its pending result, but the model's background call
may take time to finish.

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
| `CARAXES_WHISPER_MODEL_PATH` | `%LOCALAPPDATA%\Caraxes\models\faster-whisper-base` | Local Faster-Whisper model directory |
| `CARAXES_WHISPER_DEVICE` | `cpu` | Faster-Whisper device (`cpu` or `cuda`) |
| `CARAXES_WHISPER_COMPUTE_TYPE` | `int8` | Faster-Whisper compute type |
| `CARAXES_TTS_BACKEND` | `auto` | Offline speech backend (`auto`, `piper`, or `sapi`) |
| `CARAXES_PIPER_VOICE_PATH` | `%LOCALAPPDATA%\Caraxes\voices\en_US-lessac-medium.onnx` | Local Piper `.onnx` voice file |
| `CARAXES_MAX_RECORDING_SECONDS` | `30` | Maximum in-memory microphone capture |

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
tests run using the offscreen platform and do not require a live AI provider,
microphone, downloaded voice model, or API key. Speech tests mock the audio
device and model interfaces.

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

Memory and automation navigation are placeholders and do not perform or
persist actions. Wake-word detection, Windows controls, internet search,
persistent memory, and automation remain unimplemented.

## Current scope

Implemented: AI provider interfaces and adapters, availability checks,
automatic privacy-first routing, provider fallback, bounded in-memory
conversation context, local Faster-Whisper transcription, offline TTS
synthesis (Piper with Windows SAPI fallback), and background voice controls.

Not implemented: wake-word detection, Windows controls, automation, web
search, or persistent memory.

# Caraxes

Caraxes is a planned hybrid AI personal desktop assistant for Windows 10/11,
with voice and text interaction. Its proposed foundation is Python, PySide6
with Qt WebEngine, a web-based interface, interchangeable local and cloud AI
providers, and SQLite for opt-in persistent memory.

Development is checkpoint-based. Only Checkpoint 1, project architecture and
foundation, is in scope at this stage. No runnable assistant, AI integration,
voice system, automation, or desktop controls have been implemented.

## Project documents

- [Architecture](ARCHITECTURE.md) describes the module boundaries, data flow,
  configuration, and security model.
- [Development status](DEVELOPMENT_STATUS.md) tracks all 12 checkpoints and
  their current state.
- [Changelog](CHANGELOG.md) records project changes.

## Development environment

- Windows 10 or 11
- Python 3.12 (initial compatibility baseline; other versions are not yet
  declared supported)
- Git

Create and activate a virtual environment from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Check that the current Python package scaffold compiles:

```powershell
python -m compileall -q src
```

The pytest configuration and optional development dependency are in place,
but behavior tests and an application entry point will be introduced with
the checkpoints that add testable behavior. There is no application to launch
yet.

## Configuration and secrets

Copy `.env.example` to `.env` only for local development and fill in values
when a later checkpoint introduces the corresponding provider. `.env` is
ignored by Git. Never commit API keys, tokens, private user data, or populated
environment files. Do not log secret values.

See [ARCHITECTURE.md](ARCHITECTURE.md#configuration-and-secrets) for the
configuration policy and planned environment variables.

## Current scope

Checkpoint 1 creates the architecture and documentation foundation only.
Implementation of the AI engine is gated on explicit approval to begin
Checkpoint 2.

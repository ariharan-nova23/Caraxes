import pytest

from caraxes.config import (
    InvalidConfigurationError,
    RoutingPreference,
    Settings,
    TTSBackend,
)


def test_settings_load_dotenv_and_environment_precedence(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CARAXES_ROUTING_PREFERENCE=local\nOPENAI_API_KEY=dotenv-secret\n",
        encoding="utf-8",
    )

    settings = Settings.from_env(
        env_file=env_file,
        environ={"CARAXES_ROUTING_PREFERENCE": "cloud"},
    )

    assert settings.routing_preference is RoutingPreference.CLOUD
    assert settings.openai_api_key == "dotenv-secret"
    assert "dotenv-secret" not in repr(settings)


@pytest.mark.parametrize(
    "values",
    [
        {"CARAXES_ROUTING_PREFERENCE": "sometimes"},
        {"OLLAMA_BASE_URL": "https://example.com"},
        {"OLLAMA_BASE_URL": "http://localhost:70000"},
        {"CARAXES_PROVIDER_TIMEOUT_SECONDS": "nan"},
        {"CARAXES_MAX_HISTORY_MESSAGES": "1"},
        {"OPENAI_MODEL": "  "},
        {"CARAXES_TTS_BACKEND": "cloud-tts"},
        {"CARAXES_WAKE_WORD_ENABLED": "maybe"},
        {"CARAXES_WAKE_WORD_PHRASE": "   "},
        {"CARAXES_WAKE_WORD_BUFFER_SECONDS": "3.0"},
        {"CARAXES_WAKE_WORD_BUFFER_SECONDS": "0"},
        {"CARAXES_VAD_THRESHOLD": "1.0"},
        {"CARAXES_VAD_THRESHOLD": "0"},
        {"CARAXES_VAD_SILENCE_SECONDS": "0"},
    ],
)
def test_invalid_environment_configuration_is_rejected(values):
    with pytest.raises(InvalidConfigurationError):
        Settings.from_env(environ=values)


def test_model_names_and_loopback_endpoint_are_configurable():
    settings = Settings.from_env(
        environ={
            "OLLAMA_BASE_URL": "http://127.0.0.2:11434/",
            "OLLAMA_MODEL": "custom-local",
            "OPENAI_MODEL": "custom-cloud",
        }
    )

    assert settings.ollama_base_url == "http://127.0.0.2:11434"
    assert settings.ollama_model == "custom-local"
    assert settings.openai_model == "custom-cloud"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, TTSBackend.AUTO),
        ({"CARAXES_TTS_BACKEND": "PIPER"}, TTSBackend.PIPER),
        ({"CARAXES_TTS_BACKEND": " sapi "}, TTSBackend.SAPI),
    ],
)
def test_tts_backend_defaults_and_is_configurable(env, expected):
    settings = Settings.from_env(environ=env)
    assert settings.tts_backend is expected


def test_wake_word_and_vad_settings_defaults_and_configuration():
    defaults = Settings.from_env(environ={})
    assert defaults.wake_word_enabled is False
    assert defaults.wake_word_phrase == "Hey CARAXES"
    assert defaults.wake_word_buffer_seconds == 2.5
    assert defaults.vad_threshold == 0.5
    assert defaults.vad_silence_seconds == 1.2

    configured = Settings.from_env(
        environ={
            "CARAXES_WAKE_WORD_ENABLED": "true",
            "CARAXES_WAKE_WORD_PHRASE": "  Hey Caraxes  ",
            "CARAXES_WAKE_WORD_BUFFER_SECONDS": "2.0",
            "CARAXES_VAD_THRESHOLD": "0.65",
            "CARAXES_VAD_SILENCE_SECONDS": "1.5",
        }
    )
    assert configured.wake_word_enabled is True
    assert configured.wake_word_phrase == "Hey Caraxes"
    assert configured.wake_word_buffer_seconds == 2.0
    assert configured.vad_threshold == 0.65
    assert configured.vad_silence_seconds == 1.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wake_word_phrase": "   "},
        {"wake_word_buffer_seconds": 2.6},
        {"wake_word_buffer_seconds": 0.0},
        {"vad_threshold": 0.0},
        {"vad_threshold": 1.0},
        {"vad_silence_seconds": 0.0},
    ],
)
def test_direct_settings_rejects_invalid_wake_word_or_vad_bounds(kwargs):
    with pytest.raises(InvalidConfigurationError):
        Settings(**kwargs)

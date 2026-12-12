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

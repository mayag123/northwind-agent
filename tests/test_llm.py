"""Tests for src/llm.py. No network calls, and never the real .env file."""

import pytest

from src import llm

GOOD_YAML = """
default: fast
models:
  fast:
    label: "Fast model"
    base_url: https://api.example.com/openai/v1
    model: vendor/fast-1
    api_key_env: TEST_KEY_A
    temperature: 0
  other:
    base_url: https://other.example.com/v1
    model: vendor/other-2
    api_key_env: TEST_KEY_B
"""


@pytest.fixture(autouse=True)
def no_real_dotenv(tmp_path, monkeypatch):
    """Point .env at an empty temp folder, so a real key on this computer never leaks in."""
    monkeypatch.setattr(llm, "DOTENV_PATH", tmp_path / "no.env")
    for name in ("TEST_KEY_A", "TEST_KEY_B"):
        monkeypatch.delenv(name, raising=False)


def write_yaml(tmp_path, text):
    path = tmp_path / "models.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# --- load_models -----------------------------------------------------------------------


def test_load_models_returns_default_and_models(tmp_path):
    default, models = llm.load_models(write_yaml(tmp_path, GOOD_YAML))
    assert default == "fast"
    assert set(models) == {"fast", "other"}
    assert models["fast"]["model"] == "vendor/fast-1"
    assert models["fast"]["label"] == "Fast model"


def test_load_models_fills_optional_label_and_temperature(tmp_path):
    _, models = llm.load_models(write_yaml(tmp_path, GOOD_YAML))
    assert models["other"]["label"] == "other"
    assert models["other"]["temperature"] == 0


def test_project_models_file_is_valid():
    default, models = llm.load_models()
    assert default in models


@pytest.mark.parametrize(
    "text",
    [
        "default: fast\n",  # no models section
        "models:\n  fast:\n    base_url: u\n    model: m\n    api_key_env: K\n",  # no default
        "default: missing\nmodels:\n  fast:\n    base_url: u\n    model: m\n    api_key_env: K\n",
        "default: fast\nmodels:\n  fast:\n    base_url: u\n    api_key_env: K\n",  # no model id
        "default: fast\nmodels: [unclosed\n",  # not valid YAML
        "just a string\n",
    ],
)
def test_load_models_malformed_file_raises_value_error(tmp_path, text):
    with pytest.raises(ValueError):
        llm.load_models(write_yaml(tmp_path, text))


def test_load_models_missing_file_raises_value_error(tmp_path):
    with pytest.raises(ValueError):
        llm.load_models(tmp_path / "does-not-exist.yaml")


# --- get_api_key -----------------------------------------------------------------------


def test_get_api_key_reads_environment(monkeypatch):
    monkeypatch.setenv("TEST_KEY_A", "  fake-value-123  ")
    assert llm.get_api_key("TEST_KEY_A") == "fake-value-123"


def test_get_api_key_reads_dotenv_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_KEY_A=from-dotenv-456\n", encoding="utf-8")
    monkeypatch.setattr(llm, "DOTENV_PATH", env_file)
    assert llm.get_api_key("TEST_KEY_A") == "from-dotenv-456"
    monkeypatch.delenv("TEST_KEY_A")  # load_dotenv set it; do not leak into other tests


def test_get_api_key_missing_raises_without_any_key_value(monkeypatch):
    monkeypatch.setenv("TEST_KEY_B", "gsk_other_secret_value")  # a different key that exists
    with pytest.raises(llm.MissingKeyError) as info:
        llm.get_api_key("TEST_KEY_A")
    message = str(info.value)
    assert "TEST_KEY_A" in message  # says which key is missing
    assert "gsk_other_secret_value" not in message
    assert "חסר מפתח" in message  # Hebrew, for the user


def test_get_api_key_blank_value_counts_as_missing(monkeypatch):
    monkeypatch.setenv("TEST_KEY_A", "   ")
    with pytest.raises(llm.MissingKeyError):
        llm.get_api_key("TEST_KEY_A")


# --- make_client -----------------------------------------------------------------------


def test_make_client_uses_base_url_from_config(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY_A", "fake-value-123")
    _, models = llm.load_models(write_yaml(tmp_path, GOOD_YAML))
    client = llm.make_client(models["fast"])  # builds the object only; no request is sent
    assert str(client.base_url).rstrip("/") == "https://api.example.com/openai/v1"
    assert client.api_key == "fake-value-123"
    assert client.max_retries == 0  # the agent loop owns the retry policy


def test_make_client_without_key_raises_missing_key_error(tmp_path):
    _, models = llm.load_models(write_yaml(tmp_path, GOOD_YAML))
    with pytest.raises(llm.MissingKeyError):
        llm.make_client(models["fast"])
